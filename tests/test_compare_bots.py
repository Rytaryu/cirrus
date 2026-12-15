import unittest

import compare_bots


def row(question_id, score, kind="binary", commit="aaa1111"):
    return {"question_id": question_id, "post_id": question_id, "title": f"Q{question_id}",
            "url": None, "type": kind, "commit": commit, "spot_peer_score": score}


class CompareBotsTests(unittest.TestCase):
    def test_pairs_only_questions_both_bots_were_scored_on(self) -> None:
        main = [row(1, 10.0), row(2, 5.0), row(3, None)]
        challenger = [row(1, 14.0, commit="ccc"), row(3, 2.0), row(4, 9.0)]
        pairs = compare_bots.pair_rows(main, challenger)
        self.assertEqual([p["question_id"] for p in pairs], [1])
        self.assertEqual(pairs[0]["difference"], 4.0)
        self.assertEqual(pairs[0]["challenger_commit"], "ccc")

    def pairs(self, differences, kind="binary"):
        return [{"question_id": i, "type": kind, "difference": d, "challenger_commit": "c"}
                for i, d in enumerate(differences)]

    def test_adopts_a_steady_gain_on_enough_questions(self) -> None:
        result = compare_bots.judge(self.pairs([3.0, -1.0, 4.0, 2.0] * 6))
        self.assertEqual(result["verdict"], "adopt")

    def test_needs_twenty_questions(self) -> None:
        result = compare_bots.judge(self.pairs([3.0, -1.0, 4.0, 2.0] * 4))
        self.assertEqual(result["verdict"], "keep testing")

    def test_a_type_that_got_clearly_worse_blocks_adoption(self) -> None:
        good = self.pairs([6.0, 4.0, 5.0, 7.0] * 6)
        bad = self.pairs([-3.0, -4.0, -2.0, -5.0], kind="numeric")
        result = compare_bots.judge(good + bad)
        self.assertEqual(result["worse_types"], ["numeric"])
        self.assertEqual(result["verdict"], "keep testing")

    def test_drops_after_sixty_questions_without_passing(self) -> None:
        result = compare_bots.judge(self.pairs([5.0, -5.0] * 30))
        self.assertEqual(result["verdict"], "drop")

    def test_render_shows_one_line_per_challenger_commit(self) -> None:
        pairs = self.pairs([1.0] * 3)
        report = compare_bots.render(pairs, "test")
        self.assertIn("| c | 3 |", report)
        self.assertIn("No resolved", compare_bots.render([], "test"))


if __name__ == "__main__":
    unittest.main()
