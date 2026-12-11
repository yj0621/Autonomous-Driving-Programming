import importlib.util
from pathlib import Path
import unittest

path=Path(__file__).resolve().parent.parent/'submission/session_evaluation_monitor.py'
spec=importlib.util.spec_from_file_location('session_monitor',path)
monitor=importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)

def session(i,laps,best):
    return dict(id=i,lap_count=laps,best_lap=best)

class SameSessionScoring(unittest.TestCase):
    def test_do_not_combine_fastest_time_and_highest_count_from_different_sessions(self):
        data={'sessions':[session(1,2,15.),session(2,5,17.),session(3,1,16.)],
              'best_lap':15.,'laps_completed':8,'finished':'time limit 180 s'}
        result=monitor.summarize(data,601512,3,'time limit 180 s',True)
        self.assertEqual(result['selected_session_id'],2)
        self.assertEqual(result['highest_consecutive_conflict_free_lap_count'],5)
        self.assertEqual(result['best_lap_time_within_highest_count'],17.)
        self.assertEqual(result['scorer_global_best_lap_not_used_for_selection'],15.)
        self.assertFalse(result['official_format']['stop_on_first_conflict'])

    def test_tie_break_uses_faster_time_in_tied_count(self):
        selected=monitor.choose_best_session([session(1,5,18.),session(2,5,16.)])
        self.assertEqual(selected['id'],2)

    def test_no_countable_lap_is_zero_and_no_time(self):
        data={'sessions':[session(1,0,None)],'best_lap':9.}
        result=monitor.summarize(data,1,1,'time limit 180 s',True)
        self.assertEqual(result['highest_consecutive_conflict_free_lap_count'],0)
        self.assertIsNone(result['best_lap_time_within_highest_count'])
        self.assertIsNone(result['selected_session_id'])

    def test_partial_and_blocked_laps_outside_sessions_are_not_selected(self):
        data={'sessions':[session(2,2,20.)],
              'best_lap':12.,'laps':[{'partial':True,'time':8.},{'session':None,'time':12.}],
              'laps_completed':4}
        result=monitor.summarize(data,1,5,'time limit 180 s',True)
        self.assertEqual(result['best_lap_time_within_highest_count'],20.)
        self.assertEqual(result['highest_consecutive_conflict_free_lap_count'],2)
        self.assertEqual(result['laps_completed_total'],4)

if __name__=='__main__':
    unittest.main()
