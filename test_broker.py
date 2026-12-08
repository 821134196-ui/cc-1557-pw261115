"""broker 的验证套件（标准库 unittest，直接 python3 -m unittest 运行）。

覆盖：
- 同键有序、跨键并行
- 两种模式：全批等待堵住无关键 / 只挡当前键但会成环
- 跨键环：环被检测并报告；跳过破环后依赖方不误报完成
- 依赖已过保留期：高水位确认完成；跳过记录永久保留不误报
- 消费者崩溃后的重放：未 ack 不算完成；毒消息跳过后后继不误报完成
"""

import unittest

from broker import (Broker, BlockingReport, DepStatus, Delivery, Message,
                    Mode)


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def drain(broker, max_rounds=100):
    """派发-确认循环直到没有新投递，返回所有 Delivery。"""
    out = []
    for _ in range(max_rounds):
        batch = broker.dispatch()
        if not batch:
            break
        for d in batch:
            broker.ack(d.key, d.seq)
        out.extend(batch)
    return out


class OrderingAndParallelism(unittest.TestCase):
    def test_same_key_ordered_cross_key_parallel(self):
        b = Broker()
        b.submit(Message("A", 1))
        b.submit(Message("A", 2))
        b.submit(Message("B", 1))

        first = b.dispatch()
        # 同键 in-flight 上限 1：A.2 等 A.1；不同键并行：A.1 与 B.1 同批
        self.assertEqual({(d.key, d.seq) for d in first},
                         {("A", 1), ("B", 1)})
        # 未 ack 前 A.2 不会投出
        self.assertEqual(b.dispatch(), [])
        b.ack("A", 1)
        second = b.dispatch()
        self.assertEqual([(d.key, d.seq) for d in second], [("A", 2)])

    def test_cross_key_dependency_happy_path(self):
        b = Broker()
        b.submit(Message("B", 1))
        b.submit(Message("A", 1, deps=[("B", 1)]))
        # B.1 先投；A.1 等 (B,1) 完成
        self.assertEqual([(d.key, d.seq) for d in b.dispatch()], [("B", 1)])
        self.assertEqual(b.dispatch(), [])
        chk = b.check_dep("B", 1)
        self.assertIs(chk.status, DepStatus.PENDING)
        b.ack("B", 1)
        chk = b.check_dep("B", 1)
        self.assertIs(chk.status, DepStatus.SATISFIED)
        self.assertEqual([(d.key, d.seq) for d in b.dispatch()], [("A", 1)])


class TwoModes(unittest.TestCase):
    """同一拓扑下两种模式的行为差异。"""

    def test_block_all_halts_unrelated_keys(self):
        # 注意：依赖目标 B.2 必须先于依赖方 A.1 到达，否则全批等待会
        # 停在 A.1 上使 B.2 永远投不出去（该死锁由另一测试专门验证）。
        b = Broker(mode=Mode.BLOCK_ALL)
        b.submit(Message("B", 1))
        b.submit(Message("B", 2))                    # 依赖目标先到达
        b.submit(Message("A", 1, deps=[("B", 2)]))
        b.submit(Message("C", 1))                    # 无关键
        # B.1 投出后，A.1 依赖未满足 → 整批停：无关键 C.1 也被堵住
        got = b.dispatch()
        self.assertEqual([(d.key, d.seq) for d in got], [("B", 1)])
        report = b.blocking_report()
        reasons_c1 = [r for blk in report.blocked
                      if (blk.key, blk.seq) == ("C", 1) for r in blk.reasons]
        self.assertTrue(any("全批等待" in r for r in reasons_c1),
                        f"C.1 应报告被全局停顿堵住，实际：{reasons_c1}")
        self.assertFalse(report.has_deadlock)  # 只是堵住，不是环
        # 依赖补齐后整批恢复
        b.ack("B", 1)
        drain(b)
        self.assertTrue(b.is_completed("A", 1))
        self.assertTrue(b.is_completed("C", 1))

    def test_block_key_lets_unrelated_keys_run(self):
        b = Broker(mode=Mode.BLOCK_KEY)
        b.submit(Message("B", 1))
        b.submit(Message("A", 1, deps=[("B", 2)]))   # 依赖尚未提交的 (B,2)
        b.submit(Message("C", 1))                    # 无关键
        got = b.dispatch()
        # 只挡当前键：A.1 等待，B.1、C.1 照常投出
        self.assertEqual({(d.key, d.seq) for d in got},
                         {("B", 1), ("C", 1)})
        report = b.blocking_report()
        self.assertEqual([(blk.key, blk.seq) for blk in report.blocked],
                         [("A", 1)])
        self.assertTrue(any("尚未提交" in r
                            for r in report.blocked[0].reasons))


class CrossKeyCycle(unittest.TestCase):
    def test_cycle_detected_and_reported_in_both_modes(self):
        for mode in (Mode.BLOCK_ALL, Mode.BLOCK_KEY):
            b = Broker(mode=mode)
            b.submit(Message("A", 1, deps=[("B", 1)]))
            b.submit(Message("B", 1, deps=[("A", 1)]))
            b.submit(Message("C", 1))
            got = b.dispatch()
            if mode is Mode.BLOCK_KEY:
                # 只挡成环的键，无关键照常
                self.assertEqual([(d.key, d.seq) for d in got], [("C", 1)])
            else:
                # 全批等待：无关键也被堵住
                self.assertEqual(got, [])
            report = b.blocking_report()
            self.assertTrue(report.has_deadlock,
                            f"{mode} 应检测出跨键环：\n{report}")
            self.assertEqual(len(report.cycles), 1)
            self.assertEqual(set(report.cycles[0]), {("A", 1), ("B", 1)})
            in_cycle = {(blk.key, blk.seq) for blk in report.blocked
                        if blk.in_cycle}
            self.assertEqual(in_cycle, {("A", 1), ("B", 1)})

    def test_breaking_cycle_by_skip_does_not_falsely_complete(self):
        b = Broker(mode=Mode.BLOCK_KEY)
        b.submit(Message("A", 1, deps=[("B", 1)]))
        b.submit(Message("B", 1, deps=[("A", 1)]))
        self.assertEqual(b.dispatch(), [])
        # 运维跳过 A.1 打破死环
        b.skip("A", 1)
        # 跳过不等于完成：B.1 的依赖绝不因此满足
        self.assertIs(b.check_dep("A", 1).status, DepStatus.SKIPPED)
        self.assertFalse(b.is_completed("A", 1))
        self.assertEqual(b.dispatch(), [])
        report = b.blocking_report()
        self.assertFalse(report.has_deadlock)  # 环已破
        self.assertEqual([(blk.key, blk.seq) for blk in report.blocked],
                         [("B", 1)])
        self.assertTrue(any("已被跳过" in r for r in report.blocked[0].reasons))
        # A.1 的完成记录里只有"跳过"，没有"完成"
        st = b.key_status("A")
        self.assertEqual(st.skipped, (1,))
        self.assertEqual(st.completed_seqs, ())

    def test_block_all_self_deadlock_reported_as_cycle(self):
        """全批等待特有的坑：依赖目标排在阻塞点之后 → 全局停顿死锁。"""
        b = Broker(mode=Mode.BLOCK_ALL)
        b.submit(Message("A", 1, deps=[("B", 1)]))  # A.1 先到，堵住整批
        b.submit(Message("B", 1))                    # B.1 排在阻塞点之后
        b.submit(Message("C", 1))
        self.assertEqual(b.dispatch(), [])
        report = b.blocking_report()
        # A.1 等 B.1（依赖），B.1 等 A.1（全局停顿）→ 模式导致的环被报出
        self.assertTrue(report.has_deadlock,
                        f"应检测出全局停顿死锁：\n{report}")
        self.assertEqual(set(report.cycles[0]), {("A", 1), ("B", 1)})
        reasons_c1 = [r for blk in report.blocked
                      if (blk.key, blk.seq) == ("C", 1) for r in blk.reasons]
        self.assertTrue(any("全批等待" in r for r in reasons_c1))
        # 对照：只挡当前键模式下同一拓扑可正常完成
        b2 = Broker(mode=Mode.BLOCK_KEY)
        b2.submit(Message("A", 1, deps=[("B", 1)]))
        b2.submit(Message("B", 1))
        b2.submit(Message("C", 1))
        drain(b2)
        self.assertTrue(b2.is_completed("A", 1))


class Retention(unittest.TestCase):
    def test_completed_dep_past_retention_satisfied_by_watermark(self):
        clock = FakeClock()
        b = Broker(retention=10.0, clock=clock)
        b.submit(Message("B", 1))
        b.submit(Message("B", 2))
        drain(b)  # B.1、B.2 在 t=0 完成
        self.assertIsNotNone(b.completed_record("B", 1))

        clock.advance(100.0)  # 超过保留期
        b.gc()
        # 明细已被清理……
        self.assertIsNone(b.completed_record("B", 1))
        self.assertEqual(b.key_status("B").retained_completions, ())
        # ……但高水位仍确认完成，依赖不误报、不误堵
        chk = b.check_dep("B", 1)
        self.assertIs(chk.status, DepStatus.SATISFIED)
        self.assertIn("保留期", chk.reason)
        b.submit(Message("A", 1, deps=[("B", 1)]))
        self.assertEqual([(d.key, d.seq) for d in b.dispatch()], [("A", 1)])

    def test_skipped_dep_survives_retention_no_false_completion(self):
        clock = FakeClock()
        b = Broker(retention=10.0, clock=clock)
        b.submit(Message("B", 1))   # 将被跳过
        b.submit(Message("B", 2))   # 正常完成
        b.dispatch()
        b.skip("B", 1)
        drain(b)                    # B.2 在 t=0 完成
        self.assertEqual(b.key_status("B").resolved_up_to, 2)

        clock.advance(100.0)
        b.gc()  # 保留期清理不得清掉跳过记录
        # 过了保留期：B.1 仍是"已跳过"，绝不因高水位覆盖而误报完成
        self.assertIs(b.check_dep("B", 1).status, DepStatus.SKIPPED)
        self.assertFalse(b.is_completed("B", 1))
        # B.2 仍是"已完成（高水位确认）"
        self.assertIs(b.check_dep("B", 2).status, DepStatus.SATISFIED)
        self.assertTrue(b.is_completed("B", 2))
        st = b.key_status("B")
        self.assertEqual(st.skipped, (1,))
        self.assertEqual(st.completed_seqs, (2,))


class CrashReplay(unittest.TestCase):
    def test_crash_replay_and_poison_skip_no_false_completion(self):
        b = Broker(mode=Mode.BLOCK_KEY)
        b.submit(Message("K", 1, payload="ok"))
        b.submit(Message("K", 2, payload="poison"))
        b.submit(Message("K", 3, payload="ok"))
        b.submit(Message("D", 1, deps=[("K", 2)]))  # 依赖将成为毒消息

        # K.1 投出后消费者崩溃（未 ack）
        self.assertEqual([(d.key, d.seq) for d in b.dispatch()], [("K", 1)])
        b.consumer_crash()
        # 重放：K.1 以第 2 次投递重投
        replay = b.dispatch()
        self.assertEqual([(d.key, d.seq) for d in replay], [("K", 1)])
        self.assertEqual(replay[0].attempt, 2)
        self.assertTrue(replay[0].redelivered)
        # 关键：重放期间、重新 ack 之前，(K,1) 不得被视为已完成
        self.assertIs(b.check_dep("K", 1).status, DepStatus.PENDING)
        self.assertFalse(b.is_completed("K", 1))
        b.ack("K", 1)

        # K.2 是毒消息：两次投递两次崩溃
        for _ in range(2):
            self.assertEqual([(d.key, d.seq) for d in b.dispatch()],
                             [("K", 2)])
            b.consumer_crash()
        # 运维跳过毒消息
        b.skip("K", 2)
        # 后继 K.3 正常派发完成
        self.assertEqual([(d.key, d.seq) for d in b.dispatch()], [("K", 3)])
        b.ack("K", 3)

        # 验证：跳过 K.2 不会使后继误报完成
        self.assertFalse(b.is_completed("K", 2))
        self.assertTrue(b.is_completed("K", 1))
        self.assertTrue(b.is_completed("K", 3))
        st = b.key_status("K")
        self.assertEqual(st.completed_seqs, (1, 3))  # 完成集有洞，不是"到 3 全完成"
        self.assertEqual(st.skipped, (2,))
        self.assertEqual(st.resolved_up_to, 3)
        # 依赖毒消息的 D.1 永远阻塞，原因是"已被跳过"，而非放行
        self.assertIs(b.check_dep("K", 2).status, DepStatus.SKIPPED)
        self.assertEqual(b.dispatch(), [])
        report = b.blocking_report()
        self.assertEqual([(blk.key, blk.seq) for blk in report.blocked],
                         [("D", 1)])
        self.assertTrue(any("已被跳过" in r for r in report.blocked[0].reasons))
        self.assertFalse(report.blocked[0].in_cycle)

    def test_unacked_redelivery_does_not_satisfy_dependents(self):
        b = Broker()
        b.submit(Message("K", 1))
        b.submit(Message("D", 1, deps=[("K", 1)]))
        b.dispatch()          # K.1 投出
        b.consumer_crash()    # 崩溃，K.1 重新排队
        # 即使 K.1 已经投过一次，未 ack 前 D.1 不得放行
        got = b.dispatch()
        self.assertEqual([(d.key, d.seq) for d in got], [("K", 1)])
        b.ack("K", 1)
        self.assertEqual([(d.key, d.seq) for d in b.dispatch()], [("D", 1)])


class DependencyTiming(unittest.TestCase):
    def test_dep_on_not_yet_submitted_seq(self):
        b = Broker()
        b.submit(Message("A", 1, deps=[("B", 2)]))
        b.submit(Message("B", 1))
        self.assertEqual([(d.key, d.seq) for d in b.dispatch()], [("B", 1)])
        report = b.blocking_report()
        self.assertTrue(any("尚未提交" in r
                            for blk in report.blocked for r in blk.reasons))
        b.ack("B", 1)
        b.submit(Message("B", 2))
        drain(b)
        self.assertTrue(b.is_completed("A", 1))

    def test_out_of_order_submit_rejected(self):
        b = Broker()
        b.submit(Message("A", 1))
        with self.assertRaises(ValueError):
            b.submit(Message("A", 3))  # 跳号
        with self.assertRaises(ValueError):
            b.submit(Message("A", 1))  # 重复

    def test_invalid_ack_and_skip_rejected(self):
        b = Broker()
        b.submit(Message("A", 1))
        with self.assertRaises(ValueError):
            b.ack("A", 1)       # 未投出不能 ack
        with self.assertRaises(ValueError):
            b.ack("ZZ", 9)      # 未知键
        b.dispatch()
        b.ack("A", 1)
        with self.assertRaises(ValueError):
            b.skip("A", 1)      # 已完成不能跳过
        with self.assertRaises(ValueError):
            b.skip("A", 99)     # 不存在


class ReportFormat(unittest.TestCase):
    def test_report_is_printable_and_mentions_cycle(self):
        b = Broker(mode=Mode.BLOCK_KEY)
        b.submit(Message("A", 1, deps=[("B", 1)]))
        b.submit(Message("B", 1, deps=[("A", 1)]))
        b.dispatch()
        text = str(b.blocking_report())
        self.assertIn("依赖环", text)
        self.assertIn("('A', 1)", text)
        self.assertIn("('B', 1)", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
