"""Demo-only client that disconnects after receiving its first aggregation job."""
from client import client as client_module


class DisconnectDemoClient(client_module.Client):
    def handle_aggregation(self, message, conn):
        self.monitor.update(phase="error", reason="Desconexión deliberada de la demostración")
        raise SystemExit(3)


if __name__ == "__main__":
    client_module.Client = DisconnectDemoClient
    client_module.main()
