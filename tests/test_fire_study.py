import copy
import unittest

import numpy as np

from fire_study import alarm_metrics, first_alarm, load_config, policy_order, make_jobs


def record(index,label,probabilities):
    return dict(index=index,label=label,target='fire',threshold=.8,fill_rgb=0,
                history=[dict(probability=p,decision_ns=(i+1)*100000000,tiles=i+1)
                         for i,p in enumerate(probabilities)],wire_bytes=1000,
                unused_transmitted_tiles=0,decision_ns=len(probabilities)*100000000)


class StudyContracts(unittest.TestCase):
    def test_finite_manifest_and_complete_main_cells(self):
        rows=[dict(split=split,reference_index=base+i,label=int(i<337) if split=='test' else i%2,
                   cluster=f'{split}-{i//2}',canvas_sha256=f'{base+i:064x}')
              for split,base,n in [('test',0,743),('val',1000,741)] for i in range(n)]
        cfg=load_config()
        jobs=make_jobs(rows,cfg)
        self.assertEqual(len(jobs),39213)
        self.assertEqual(jobs,make_jobs(rows,cfg))
        for m in cfg['methods']:
            for rate in cfg['rates_bps']:
                main=[j for j in jobs if j['phase']=='main' and j['method']==m['id'] and j['rate_bps']==rate]
                self.assertEqual(len(main),743)
                self.assertEqual(sum(j['label'] for j in main),337)

    def test_deadline_denominator_includes_missed_fire(self):
        rows=[record(1,1,[.2,.9]),record(2,1,[.8,.01]),record(3,0,[.99])]
        m=alarm_metrics(rows,[100,200],1000)
        self.assertEqual(m['curve'][0]['recall'],0)
        self.assertEqual(m['curve'][1]['recall'],.5)
        self.assertEqual(m['restricted_mean_alarm_ms'],600)
        self.assertEqual((m['tp'],m['fn'],m['fp']),(1,1,1))

    def test_nonfire_confidence_does_not_alarm(self):
        self.assertIsNone(first_alarm(record(1,0,[.001,.01,.8])))

    def test_no_stop_retains_first_false_alarm(self):
        self.assertEqual(first_alarm(record(1,0,[.9,.01])),100)

    def test_legacy_protocol_rejected(self):
        r=record(1,1,[.9]);r['target']='predicted_class'
        with self.assertRaises(ValueError):first_alarm(r)

    def test_duplicates_cannot_inflate_sample_count(self):
        r=record(1,1,[.9])
        with self.assertRaises(ValueError):alarm_metrics([r,copy.deepcopy(r),record(2,0,[.1])],[100])

    def test_native_modes_and_policy_permutations(self):
        cfg=load_config();image=np.zeros((256,256,3),np.uint8)
        for m in cfg['methods']:
            order=policy_order(image,m,np.arange(255,-1,-1))
            self.assertEqual(len(set(order)),256)
        texture=next(m for m in cfg['methods'] if m['id']=='texture')
        self.assertTrue(np.array_equal(policy_order(image,texture),np.arange(256)))
        image[:16,16:32]=np.indices((16,16)).sum(0)[:,:,None]%2*255
        self.assertEqual(policy_order(image,texture)[0],1)

    def test_random_seeds_are_distinct_and_reproducible(self):
        cfg=load_config();image=np.zeros((256,256,3),np.uint8)
        orders=[policy_order(image,m) for m in cfg['methods'] if m['group']=='random']
        self.assertEqual(len({tuple(o) for o in orders}),3)
        methods=[m for m in cfg['methods'] if m['group']=='random']
        self.assertTrue(np.array_equal(orders[0],policy_order(image+1,methods[0])))


if __name__=='__main__':unittest.main()
