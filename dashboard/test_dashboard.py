"""Contract checks for telemetry, live CSV reading and the read-only HTTP API."""
import json
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

from common.monitoring import RunMonitor
from common.telemetry import MIB, communication_totals, round_traffic
from dashboard.server import Repository, make_handler, read_csv, read_json, run_state


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.folder = self.root / "example" / "server_output"
        self.folder.mkdir(parents=True)
        self.repo = Repository(self.root)
        (self.folder / "run_config.json").write_text(json.dumps({
            "strategy": "fedavg", "config": {"rounds": 2, "expected_client_ids": ["c1", "c2"],
                "encryption": {"enabled": True, "key_file": "sensitive-key-path"}}}), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_heartbeat_expiry_and_terminal_state(self):
        monitor = RunMonitor(self.folder)
        monitor.update(phase="collecting", round=1)
        self.assertEqual(run_state(self.folder)[0], "live")
        payload = json.loads(monitor.path.read_text())
        payload["updated_at"] = time.time() - 20
        monitor.path.write_text(json.dumps(payload))
        self.assertEqual(run_state(self.folder)[0], "stale")
        monitor.close("interrupted")
        self.assertEqual(run_state(self.folder)[0], "interrupted")

    def test_fast_phase_transitions_survive_heartbeat_and_are_bounded(self):
        monitor = RunMonitor(self.folder)
        for phase in ("distributing", "collecting", "aggregating"):
            monitor.update(phase=phase, round=1)
        monitor.update()
        events = self.repo.details("example/server_output")["live"]["phase_history"]
        self.assertEqual([e["phase"] for e in events], ["distributing", "collecting", "aggregating"])
        self.assertTrue(all(e["round"] == 1 and isinstance(e["at"], float) for e in events))
        for number in range(2, 106):
            monitor.update(phase="distributing", round=number)
        self.assertEqual(len(read_json(monitor.path)["phase_history"]), 100)

    def test_only_complete_csv_rows_and_finite_numbers_are_exposed(self):
        path = self.folder / "metrics.csv"
        path.write_text("round,test_acc,test_loss\n0,0.1,NaN\n1,0.", encoding="utf-8")
        self.assertEqual(read_csv(path), [{"round": 0., "test_acc": .1, "test_loss": None}])
        with path.open("a", encoding="utf-8") as handle:
            handle.write("6,0.8\n")
        self.assertEqual(read_csv(path)[-1]["test_acc"], .6)

    def test_efficiency_backfills_legacy_runs_from_traffic_deltas(self):
        path = self.folder / "metrics.csv"
        path.write_text("round,updates_ok,bytes_sent_total,bytes_received_total\n"
                        f"0,0,10,20\n1,4,{10+MIB},{20+MIB}\n2,1,{10+2*MIB},{20+MIB}\n", encoding="utf-8")
        details = self.repo.details("example/server_output")
        self.assertNotIn("updates_per_mib", details["metrics"][0])
        self.assertEqual(details["metrics"][1]["updates_per_mib"], 2)
        self.assertEqual(details["metrics"][2]["sent_mib"], 1)
        self.assertEqual(details["communication"]["updates_per_mib"], 5/3)
        self.assertNotIn("updates_per_mib", read_csv(path)[1])

    def test_efficiency_rejects_missing_rounds_and_reset_counters(self):
        start = {"round": 0, "bytes_sent_total": 10, "bytes_received_total": 20}
        last = {"round": 2, "bytes_sent_total": 50, "bytes_received_total": 70, "updates_ok": 2}
        self.assertEqual(communication_totals([start, last]), {})
        self.assertIsNone(round_traffic(start, {**last, "round": 1, "bytes_sent_total": 1}))
        self.assertIsNone(communication_totals([start, {**start, "round": 1, "updates_ok": 0}])["updates_per_mib"])

    def test_clients_are_not_marked_live_after_completion(self):
        monitor = RunMonitor(self.folder)
        monitor.client("c1", status="training", partition="iid", n_train=10)
        self.assertEqual(self.repo.details("example/server_output")["clients"][0]["status"], "training")
        monitor.close("completed")
        details = self.repo.details("example/server_output")
        self.assertEqual(details["clients"][0]["status"], "archived")
        self.assertEqual(details["partition"], "iid")
        self.assertNotIn("sensitive-key-path", json.dumps(details))

    def test_legacy_summary_and_mixed_partition(self):
        (self.folder / "summary.json").write_text(json.dumps({"ended": {"reason": "completed"},
            "clients_seen": {"c1": "cnn", "c2": "mlp"},
            "client_partitions": {"c1": "iid", "c2": "non-iid"}}))
        details = self.repo.details("example/server_output")
        self.assertEqual(details["status"], "completed")
        self.assertEqual(details["partition"], "mixed")
        self.assertEqual(len(details["clients"]), 2)

    def test_expected_clients_visible_before_first_connection(self):
        details = self.repo.details("example/server_output")
        self.assertEqual([c["id"] for c in details["clients"]], ["c1", "c2"])

    def test_elections_are_exposed_after_process_completion(self):
        history=[{"round":1,"selected":"c2","status":"completed","policy":"round_robin"}]
        monitor=RunMonitor(self.folder,architecture="delegated",aggregation_history=history,
                           selection_count={"c1":0,"c2":1})
        monitor.close("completed")
        details=self.repo.details("example/server_output")
        self.assertEqual(details["architecture"],"delegated")
        self.assertEqual(details["aggregation_history"],history)
        self.assertEqual(details["selection_count"]["c2"],1)

    def test_local_console_client_can_wait_without_server_run(self):
        client_root = self.root / "local_clients"
        monitor = RunMonitor(client_root / "c4_process", role="client", client_id="c4",
                             pid=1234, server_host="127.0.0.1", server_port=5000,
                             dataset="Fashion-MNIST", partition="non-iid")
        monitor.update(phase="retrying")
        repo = Repository(self.root / "no_runs", client_root=client_root)
        self.assertEqual(repo.catalog(), [])
        clients = repo.local_clients()
        self.assertEqual(clients[0]["status"], "retrying")
        self.assertTrue(clients[0]["active"])
        monitor.close("interrupted")
        self.assertFalse(repo.local_clients()[0]["active"])

    def test_old_local_process_is_not_presented_as_active(self):
        client_root = self.root / "local_clients"
        monitor = RunMonitor(client_root / "one", client_id="c1", server_host="localhost", server_port=5000)
        monitor.update(phase="connecting")
        payload = read_json(monitor.path)
        payload["updated_at"] = time.time() - 30
        monitor.path.write_text(json.dumps(payload))
        repo = Repository(self.root, client_root=client_root)
        self.assertEqual(repo.local_clients()[0]["status"], "stale")
        self.assertFalse(repo.local_clients()[0]["active"])

    def test_active_client_supersedes_old_process_at_other_destination(self):
        client_root = self.root / "local_clients"
        old = RunMonitor(client_root / "old", client_id="c1", server_host="old", server_port=5000)
        old.close("completed")
        current = RunMonitor(client_root / "new", client_id="c1", server_host="new", server_port=5000)
        current.update(phase="retrying")
        clients = Repository(self.root, client_root=client_root).local_clients()
        self.assertEqual(len(clients), 1)
        self.assertEqual(clients[0]["server_host"], "new")

    def test_numeric_client_identifiers_remain_strings(self):
        path = self.folder / "client_metrics.csv"
        path.write_text("round,client_id,status,n_train\n1,123,ok,100\n")
        rows = read_csv(path)
        self.assertEqual(rows[0]["client_id"], "123")
        details = self.repo.details("example/server_output")
        self.assertIn("123", [c["id"] for c in details["clients"]])

    def test_atomic_heartbeat_reads_during_updates(self):
        monitor = RunMonitor(self.folder)
        monitor.start()
        errors = []
        def reader():
            for _ in range(100):
                try:
                    payload = read_json(monitor.path)
                    if not payload or "updated_at" not in payload:
                        errors.append("Missing heartbeat during atomic replacement")
                except Exception as exc:
                    errors.append(exc)
        thread = threading.Thread(target=reader)
        thread.start()
        try:
            for index in range(30):
                monitor.client("c1", status="training", round=index)
            thread.join()
            self.assertEqual(errors, [])
        finally:
            monitor.close("completed")

    def test_http_routes_and_download_allowlist(self):
        (self.folder / "metrics.csv").write_text("round,test_acc\n0,0.1\n")
        server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.repo))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/api/runs") as response:
                self.assertEqual(json.load(response)["runs"][0]["id"], "example/server_output")
            with urlopen(base + "/api/download?id=example/server_output&file=metrics.csv") as response:
                self.assertIn(b"test_acc", response.read())
            for path in ("/.git/config", "/secret.key", "/api/run?id=../../", "/api/download?id=example/server_output&file=run_config.json"):
                with self.assertRaises(HTTPError) as caught:
                    urlopen(base + path)
                self.assertEqual(caught.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join()


if __name__ == "__main__":
    unittest.main()
