import json
import io
import zipfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from common.data import Shard, load_inputs
from common.model import build_model
from data.prepare_benchmarks import prepare
from server.server import Server


class BenchmarkTests(unittest.TestCase):
    def test_mnist_can_prepare_on_fresh_machine_without_keras_cache(self):
        from data.prepare_benchmarks import raw_dataset, MNIST_URL
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            buffer=io.BytesIO()
            np.savez(buffer,x_train=np.zeros((2,28,28),dtype=np.uint8),y_train=np.array([0,1]),
                     x_test=np.zeros((1,28,28),dtype=np.uint8),y_test=np.array([0]))
            payload=buffer.getvalue()
            def download(urls,target):
                self.assertEqual(urls,[MNIST_URL])
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(payload)
            with patch('data.prepare_benchmarks.Path.home',return_value=root),patch('data.prepare_benchmarks.download_file',side_effect=download),patch('data.prepare_benchmarks.MNIST_SHA256',hashlib.sha256(payload).hexdigest()):
                X,y,test_X,test_y,meta=raw_dataset('mnist',root/'raw',root/'.keras/datasets/mnist.npz')
            self.assertEqual(X.shape,(2,28,28))
            self.assertEqual(len(test_y),1)
            self.assertEqual(meta['source_urls'],[MNIST_URL])

    def test_zip_download_stops_at_complete_archive_without_waiting_for_eof(self):
        from data.benchmark_sources import download_file
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as archive:
            archive.writestr('example.txt','dataset')
        class Response:
            reads=0
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read1(self,size):
                self.reads+=1
                if self.reads>1:raise TimeoutError('Mirror kept the connection open')
                return buffer.getvalue()
        response=Response()
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'dataset.zip'
            with patch('data.benchmark_sources.urllib.request.urlopen',return_value=response):
                download_file(['https://example.invalid/dataset.zip'],target)
            self.assertTrue(zipfile.is_zipfile(target))
            self.assertEqual(response.reads,1)

    def test_public_is_disjoint_and_dirichlet_covers_private_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(42)
            X = rng.integers(0, 256, (800, 28, 28), dtype=np.uint8)
            y = np.repeat(np.arange(10), 80)
            test_X = np.full((20, 28, 28), 255, dtype=np.uint8)
            args = SimpleNamespace(raw=root, mnist_file=root/'unused', out=root, public_seed=2026,
                                   seeds=[42], alphas=[.5])
            with patch('data.prepare_benchmarks.raw_dataset', return_value=(X,y,test_X,np.arange(20)%10,{})):
                prepare('fashion_mnist',args)
            folder = root/'fashion_mnist'
            with np.load(folder/'train.npz') as train, np.load(folder/'public.npz') as public:
                private_idx = train['idx'].copy()
                self.assertFalse(set(private_idx) & set(public['idx']))
                self.assertEqual(len(train['X'])+len(public['X']),800)
                meta=json.loads((folder/'meta.json').read_text())
                self.assertAlmostEqual(meta['normalization']['mean'],float(train['X'].mean()/255.),places=7)
            for scenario in ('iid/seed_42','dirichlet/seed_42/alpha_0.5'):
                partitions=[]
                for cid in ('c1','c2','c3','c4'):
                    with np.load(folder/scenario/(cid+'.npz')) as shard:
                        partitions.extend(shard['idx'].tolist())
                self.assertEqual(len(partitions),len(set(partitions)))
                self.assertEqual(set(partitions),set(private_idx))

    def test_tabular_normalization_model_and_dataset_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            meta={'name':'uci_har','display_name':'UCI HAR','modality':'tabular',
                  'input_shape':[561],'num_classes':6,
                  'normalization':{'scale':1.,'mean':[1.]*561,'std':[2.]*561}}
            (root/'meta.json').write_text(json.dumps(meta))
            np.savez(root/'train.npz',X=np.full((12,561),3,dtype=np.float32),y=np.arange(12)%6)
            np.savez(root/'public.npz',X=np.ones((6,561),dtype=np.float32))
            shard=Shard(root/'train.npz')
            self.assertEqual(shard[0][0].shape,(561,))
            self.assertTrue(torch.all(shard[0][0]==1))
            model=build_model('mlp_tabular',6,[561])
            self.assertEqual(tuple(model(load_inputs(root/'public.npz')).shape),(6,6))
            with self.assertRaises(ValueError):
                build_model('cnn',6,[561])
            server=Server({'model':{'architecture':'mlp_tabular'},'encryption':{'enabled':False},
                           'paths':{'test_file':str(root/'train.npz'),'public_file':str(root/'public.npz'),
                                    'out_dir':str(root/'out')}})
            hello={'type':'HELLO','proto':1,'client_id':'c1','ready':True,'n_train':12,'arch':'mlp_tabular',
                   'dataset_id':'mnist','num_classes':10}
            from common.protocol import PROTO_VERSION
            hello['proto']=PROTO_VERSION
            self.assertIn('dataset',server._hello_problem(hello))
            hello.update(dataset_id='uci_har',num_classes=6)
            self.assertEqual(server._hello_problem(hello),'')


if __name__=='__main__':
    unittest.main()
