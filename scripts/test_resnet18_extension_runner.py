"""09D runner safety tests: no training, no image access, no Test evaluation."""
import sys
import unittest
from datetime import datetime,timezone,timedelta
from pathlib import Path
from unittest.mock import patch

import run_resnet18_extension as runner


class ExtensionRunnerTests(unittest.TestCase):
    def test_no_go_blocks_before_execute(self):
        plan={'viability':{'approved_for_execution':False}}
        with patch.object(runner,'execute') as execute:
            with self.assertRaisesRegex(RuntimeError,'NO-GO'):
                runner.require_execution_permission(plan)
            execute.assert_not_called()

    def test_deadline_blocks_even_with_approved_resources(self):
        now=datetime.now(timezone.utc)
        plan={'viability':{'approved_for_execution':True},'experimental_close_deadline_utc':(now-timedelta(seconds=1)).isoformat()}
        with self.assertRaisesRegex(RuntimeError,'deadline'):
            runner.require_execution_permission(plan,now)

    def test_commands_use_only_resnet_and_common_protocol(self):
        from src.classification.train import parse_args
        for seed in (42,43,44):
            argv=runner.train_command(seed,runner.BASE/f'E4_S{seed}')
            args=parse_args(argv[4:])
            self.assertEqual((args.arch,args.train_seed,args.epochs,args.batch,args.lr,args.device,args.workers),('resnet18',seed,30,32,.001,'cpu',0))
            self.assertFalse(args.smoke_test)
            self.assertNotIn('--checkpoint',argv)
            self.assertNotIn('--split',argv)
            self.assertNotIn('--confirm-final-test',argv)

    def test_original_directory_and_other_ids_rejected(self):
        with self.assertRaises(ValueError):
            runner.train_command(42,runner.ROOT/'models/runs/tesis_v2/E1_S42')
        with self.assertRaises(ValueError):
            runner.train_command(42,runner.BASE/'E1_S42')
        with self.assertRaises(ValueError):
            runner.train_command(123,runner.BASE/'E4_S123')

    def test_retry_directory_is_new_numbered_E4_only(self):
        argv=runner.train_command(43,runner.BASE/'E4_S43_attempt02')
        self.assertTrue(argv[-1].endswith('E4_S43_attempt02'))
        self.assertEqual(argv[argv.index('--arch')+1],'resnet18')


if __name__=='__main__':
    unittest.main(verbosity=2)
