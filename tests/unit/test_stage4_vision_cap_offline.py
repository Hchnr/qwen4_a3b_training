import unittest
from tools.flash_next_stage4_vision_cap_offline import patterns_for, verify_solution, solve

class CapTest(unittest.TestCase):
    def test_independent_coverage_and_rejections(self):
        types=((1024,100,48),)
        patterns=patterns_for(types,750)
        counts=[24 if p == (0,0) else 0 for p in patterns]
        self.assertEqual(verify_solution(types,750,patterns,counts),200)
        with self.assertRaises(ValueError): verify_solution(types,750,patterns,[0]*len(counts))
        with self.assertRaises(ValueError): verify_solution(types,750,[(0,0,0)],[24])
        with self.assertRaises(ValueError): verify_solution(types,750,patterns,[x+1 for x in counts])

    def test_solver_feasible_and_unproven(self):
        self.assertEqual(solve(((1024,100,48),),750),200)
        self.assertIsNone(solve(((1024,100,49),),750))

    def test_four_document_packs_and_limits(self):
        types=((512,200,96),)
        patterns=patterns_for(types,960,4)
        counts=[24 if p == (0,0,0,0) else 0 for p in patterns]
        self.assertEqual(verify_solution(types,960,patterns,counts,4),800)
        with self.assertRaises(ValueError): verify_solution(types,960,patterns,counts,3)
        self.assertEqual(solve(types,960,max_docs=4),800)
        self.assertIsNone(solve(types,960,max_docs=3))

if __name__ == '__main__': unittest.main()
