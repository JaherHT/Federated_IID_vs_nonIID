import unittest
import numpy as np

from common.selection import AggregatorSelector
from common.aggregation import aggregate_arrays, aggregate_payloads
from client.client import Client


class SelectionTests(unittest.TestCase):
    def candidates(self):
        return [{"id": f"c{i}", "active": True, "cpu": 20., "ram": 30., "latency_ms": 10., "reliability": 1.} for i in range(1,5)]

    def test_round_robin_skips_offline_and_unknown_ids(self):
        selector=AggregatorSelector(['c3','c1','c2'])
        clients=[{'id':'c1','active':True},{'id':'c2','active':False},{'id':'c3','active':True},{'id':'unregistered','active':True}]
        self.assertEqual([selector.select(clients,'round_robin') for _ in range(5)],['c1','c3','c1','c3','c1'])

    def test_lottery_is_reproducible_for_same_ordered_candidates(self):
        a,b=AggregatorSelector(['c1','c2','c3','c4']),AggregatorSelector(['c4','c3','c2','c1'])
        x=[a.select(self.candidates(),'lottery') for _ in range(20)]
        y=[b.select(list(reversed(self.candidates())),'lottery') for _ in range(20)]
        self.assertEqual(x,y)
        self.assertGreater(len(set(x)),1)

    def test_adaptive_measures_resources_and_soft_fairness(self):
        selector=AggregatorSelector(['c1','c2','c3','c4'])
        clients=self.candidates()
        self.assertEqual([selector.select(clients,'adaptive') for _ in range(4)],['c1','c2','c3','c4'])
        clients[3].update(cpu=0,ram=0,latency_ms=0)
        self.assertEqual(selector.select(clients,'adaptive'),'c4')
        self.assertIn('c4',selector.last_decision['scores'])
        terms = selector.last_decision['score_terms']['c4']
        self.assertAlmostEqual(sum(terms.values()), selector.last_decision['scores']['c4'])
        self.assertAlmostEqual(terms['fairness'], .05)

    def test_invalid_or_missing_resource_measurements_are_not_invented(self):
        selector=AggregatorSelector(['c1','c2'])
        for value in (None,float('nan'),float('inf'),-5,101,True):
            clients=[{'id':'c1','cpu':value,'ram':10,'latency_ms':1,'reliability':1}]
            with self.assertRaises(RuntimeError):selector.select(clients,'adaptive')
        with self.assertRaises(RuntimeError):selector.select([], 'round_robin')
        with self.assertRaises(ValueError):AggregatorSelector(['c1','c1'])
        with self.assertRaises(ValueError):selector.select([], 'unknown')


class AggregationTests(unittest.TestCase):
    def test_weighted_mean_median_and_trimmed_mean_with_outlier(self):
        arrays=[np.array([v],dtype=np.float32) for v in (0,1,2,100)]
        counts=[1,1,1,7]
        np.testing.assert_allclose(aggregate_arrays(arrays,counts,'fedavg'),[70.3],rtol=1e-6)
        np.testing.assert_allclose(aggregate_arrays(arrays,counts,'median'),[1.5])
        np.testing.assert_allclose(aggregate_arrays(arrays,counts,'trimmed_mean'),[1.5])

    def test_probability_aggregation_is_normalized_for_each_method(self):
        updates=[{'n_train':i+1,'probs':np.array([[.8,.1,.1],[.1,.2,.7]],dtype=np.float32)} for i in range(4)]
        for method in ('fedavg','median','trimmed_mean','geometric_median'):
            result=aggregate_payloads(updates,'logits',method)
            np.testing.assert_allclose(result.sum(axis=1),[1,1],rtol=1e-6)
            self.assertEqual(result.dtype,np.float32)

    def test_geometric_median_uses_joint_parameter_distances(self):
        vectors = [(0., 0.), (2., 0.), (1., np.sqrt(3)), (1., np.sqrt(3)/3)]
        updates = [{'n_train': 1, 'delta': {'a': np.array([x], np.float32), 'b': np.array([y], np.float32)}}
                   for x, y in vectors]
        geometric = aggregate_payloads(updates, 'fedavg', 'geometric_median')
        coordinate = aggregate_payloads(updates, 'fedavg', 'median')
        np.testing.assert_allclose(geometric['a'], [1.], atol=1e-5)
        np.testing.assert_allclose(geometric['b'], [np.sqrt(3)/3], atol=1e-5)
        self.assertLess(float(coordinate['b'][0]), float(geometric['b'][0]))

    def test_rejects_invalid_shapes_values_and_counts(self):
        good=np.zeros(3,dtype=np.float32)
        for other in (np.zeros(4,dtype=np.float32),np.full(3,np.nan,dtype=np.float32),np.zeros(3,dtype=np.float64)):
            with self.assertRaises(ValueError):aggregate_arrays([good,other],[1,1])
        with self.assertRaises(ValueError):aggregate_arrays([good],[0])
        with self.assertRaises(ValueError):aggregate_arrays([good],[1],trim_ratio=.5)

    def test_real_client_handler_computes_and_records_the_job(self):
        class Monitor:
            def update(self,**fields):pass
        class Connection:
            def send(self,message):self.response=message
        client=Client.__new__(Client)
        client.client_id='c1'
        client.monitor=Monitor()
        client.data_meta={'name':'test'}
        client.history=[{'round':1}]
        import torch
        client.model=torch.nn.Linear(2,1,bias=False)
        updates=[{'client_id':'c1','n_train':1,'delta':{'weight':np.array([[1.,2.]],dtype=np.float32)}},
                 {'client_id':'c2','n_train':3,'delta':{'weight':np.array([[3.,4.]],dtype=np.float32)}}]
        conn=Connection()
        client.handle_aggregation({'round':1,'token':'job','dataset_id':'test','method':'fedavg','strategy':'fedavg','updates':updates},conn)
        self.assertTrue(conn.response['ok'])
        np.testing.assert_allclose(conn.response['result']['weight'],[[2.5,3.5]])
        self.assertEqual(conn.response['contributors'],['c1','c2'])
        self.assertEqual(conn.response['total_samples'],4)


if __name__=='__main__':unittest.main()
