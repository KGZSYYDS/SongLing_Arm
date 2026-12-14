from pathlib import Path
import sys
import threading
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'data-collecting'))
from piperx_toolkit.deploy.artifact_writer import LatestArtifactWriter


class DeploymentArtifactTests(unittest.TestCase):
    def test_blocked_disk_write_does_not_block_new_inference_results(self):
        entered=threading.Event();release=threading.Event();submitted=threading.Event();saved=[]
        def save(value):
            if value==1:entered.set();release.wait(2)
            saved.append(value)
        writer=LatestArtifactWriter(save,interval=0)
        writer.submit(1);self.assertTrue(entered.wait(1))
        def produce():
            writer.submit(2);writer.submit(3);submitted.set()
        producer=threading.Thread(target=produce);producer.start()
        self.assertTrue(submitted.wait(.2),'disk write blocked publication of the next result')
        release.set();producer.join(1);writer.close()
        self.assertEqual(saved,[1,3])

    def test_close_flushes_the_latest_pending_diagnostic(self):
        saved=[]
        writer=LatestArtifactWriter(saved.append,interval=60)
        writer.submit('latest');writer.close()
        self.assertEqual(saved,['latest'])
        self.assertFalse(writer.thread.is_alive())


if __name__=='__main__':unittest.main()
