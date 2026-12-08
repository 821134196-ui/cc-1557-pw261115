"""本地消息代理：同键有序、跨键并行、少数消息带跨键依赖。

派发规则
--------
- 同键消息严格按 seq 升序派发，同一键同一时刻最多一条在处理（in-flight）。
- 不同键互不阻塞，可并行派发。
- 消息可声明依赖 deps=[(key, seq), ...]：依赖目标"完成"后才可派发本条。

两种模式（依赖未满足时的行为）
------------------------------
- Mode.BLOCK_ALL（全批等待）：扫描到第一条依赖未满足的消息即停下整批派发。
  缺点：无关键也被堵住；若依赖目标排在阻塞点之后，会形成全局停顿死锁。
- Mode.BLOCK_KEY（只挡当前键）：仅该键等待，其余键继续。
  缺点：跨键依赖可能形成永远等不完的环（A 等 B、B 等 A）。

两种模式都通过 blocking_report() 输出每条待派发消息的阻塞原因，并对
等待图做环检测，把"等不完的环"明确报出来。

跳过（skip）与"不误报完成"
---------------------------
- skip(key, seq) 把一条待派发/在处理的消息永久标记为"已跳过"（如毒消息、
  打破死环）。跳过记录永久保留，gc() 不会清除。
- 高水位 watermark 只表示"[base, watermark] 已了结（完成或跳过）"，
  完成与否必须分开查询：is_completed() 对跳过的 seq 返回 False。
- 依赖被跳过消息的消息永远阻塞，原因明确为"已被跳过"，绝不会被当作
  "依赖已完成"而放行——跳过一条消息不会使后继误报完成。
- 保留期（retention）只清理完成明细（completed 记录）；高水位与跳过集
  合保留，因此过了保留期：已完成的依赖仍判"已完成（高水位确认）"，
  已跳过的依赖仍判"已被跳过"。

崩溃与重放
----------
- dispatch() 返回的 Delivery 未 ack 前不算完成；consumer_crash() 把所有
  in-flight 消息重新排队，下次 dispatch 以 attempt>=2 重投（redelivered）。
- 只有 ack 才推进完成状态，因此重放期间依赖检查不会把未确认的消息误报
  为已完成。

非线程安全：本地单线程使用；多线程环境请自行加锁。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Hashable, Iterable


class Mode(Enum):
    BLOCK_ALL = "block_all"  # 全批等待：任一依赖未满足即整批暂停
    BLOCK_KEY = "block_key"  # 只挡当前键：其余键继续派发


class DepStatus(Enum):
    SATISFIED = "satisfied"  # 依赖已完成
    PENDING = "pending"      # 依赖未完成：排队中 / 处理中 / 尚未提交
    SKIPPED = "skipped"      # 依赖已被跳过，永远不会完成


@dataclass(frozen=True)
class Dep:
    key: Hashable
    seq: int


@dataclass(frozen=True)
class Message:
    key: Hashable
    seq: int
    payload: Any = None
    deps: Iterable = ()  # Dep 或 (key, seq) 元组


@dataclass(frozen=True)
class DepCheck:
    status: DepStatus
    reason: str


@dataclass(frozen=True)
class Delivery:
    """一次投递。attempt>1 表示崩溃后的重投。"""
    key: Hashable
    seq: int
    payload: Any
    attempt: int

    @property
    def redelivered(self) -> bool:
        return self.attempt > 1


@dataclass(frozen=True)
class _Completion:
    seq: int
    finished_at: float
    attempts: int


@dataclass(eq=False)
class _Entry:
    msg: Message
    deps: tuple  # tuple[Dep, ...]，已规范化
    arrival: int  # 全局到达序号，决定扫描顺序


@dataclass
class _KeyState:
    key: Hashable
    base: int                     # 该键第一个 seq
    next_submit: int              # 下一个必须提交的 seq（强制连续）
    pending: deque                # deque[_Entry]，seq 升序且连续（跳过的不在内）
    inflight: _Entry | None
    skipped: set                  # set[int]，永久保留，gc 不清
    acked_unabsorbed: set         # set[int]，已 ack 待并入高水位
    watermark: int                # [base, watermark] 已了结（完成或跳过）
    completed: dict               # seq -> _Completion，完成明细，gc 按保留期清理


@dataclass(frozen=True)
class KeyStatus:
    key: Hashable
    base: int
    resolved_up_to: int           # 高水位：已了结（完成或跳过）到的 seq
    skipped: tuple                # 已跳过的 seq（升序）
    inflight: int | None
    pending: tuple
    retained_completions: tuple   # 明细仍在保留期内的已完成 seq

    @property
    def completed_seqs(self) -> tuple:
        """真正完成的 seq = 高水位覆盖区间减去跳过集合。"""
        return tuple(s for s in range(self.base, self.resolved_up_to + 1)
                     if s not in set(self.skipped))


@dataclass(frozen=True)
class BlockedMessage:
    key: Hashable
    seq: int
    reasons: tuple
    in_cycle: bool


@dataclass(frozen=True)
class BlockingReport:
    mode: Mode
    blocked: tuple                # tuple[BlockedMessage, ...]
    ready: tuple                  # tuple[(key, seq), ...] 现在就可派发的队首
    cycles: tuple                 # tuple[((key, seq), ...), ...] 每个环一条路径

    @property
    def has_deadlock(self) -> bool:
        return bool(self.cycles)

    def __str__(self) -> str:
        lines = [f"阻塞报告（模式={self.mode.value}，"
                 f"待派发={len(self.blocked) + len(self.ready)}，"
                 f"可派发={len(self.ready)}，依赖环={len(self.cycles)}）"]
        for b in self.blocked:
            mark = " 【在依赖环中】" if b.in_cycle else ""
            lines.append(f"  ({b.key!r}, {b.seq}){mark}：")
            for r in b.reasons:
                lines.append(f"    - {r}")
        for i, cyc in enumerate(self.cycles, 1):
            path = " → ".join(f"({k!r}, {s})" for k, s in cyc)
            lines.append(f"依赖环 {i}：{path}")
        if not self.blocked and not self.cycles:
            lines.append("  （无阻塞）")
        return "\n".join(lines)


class Broker:
    def __init__(self,
                 mode: Mode = Mode.BLOCK_KEY,
                 retention: float = 300.0,
                 clock: Callable[[], float] | None = None):
        self.mode = mode
        self.retention = retention
        self.clock = clock or time.monotonic
        self._keys: dict[Hashable, _KeyState] = {}
        self._arrival = 0
        self._attempts: dict[tuple, int] = {}

    # ---------------------------------------------------------------- 写入侧

    def submit(self, msg: Message) -> None:
        """提交消息。同一键的 seq 必须连续递增（首条任意），否则抛 ValueError。"""
        deps = tuple(d if isinstance(d, Dep) else Dep(*d) for d in msg.deps)
        ks = self._keys.get(msg.key)
        if ks is None:
            ks = _KeyState(key=msg.key, base=msg.seq, next_submit=msg.seq,
                           pending=deque(), inflight=None, skipped=set(),
                           acked_unabsorbed=set(), watermark=msg.seq - 1,
                           completed={})
            self._keys[msg.key] = ks
        if msg.seq != ks.next_submit:
            raise ValueError(
                f"键 {msg.key!r} 的 seq 必须连续：期望 {ks.next_submit}，"
                f"收到 {msg.seq}")
        ks.next_submit += 1
        self._arrival += 1
        ks.pending.append(_Entry(msg=msg, deps=deps, arrival=self._arrival))

    def dispatch(self) -> list[Delivery]:
        """跑一轮派发：每个可派发的键至多投出一条（同键有序，in-flight 上限 1）。"""
        deliveries: list[Delivery] = []
        for ks in self._scannable_heads():
            head = ks.pending[0]
            unmet = [d for d in head.deps
                     if self.check_dep(d.key, d.seq).status is not DepStatus.SATISFIED]
            if unmet:
                if self.mode is Mode.BLOCK_ALL:
                    break      # 全批等待：整批停在第一条依赖未满足的消息上
                continue       # 只挡当前键：跳过该键，其余键继续
            ks.inflight = ks.pending.popleft()
            ident = (head.msg.key, head.msg.seq)
            self._attempts[ident] = self._attempts.get(ident, 0) + 1
            deliveries.append(Delivery(key=head.msg.key, seq=head.msg.seq,
                                       payload=head.msg.payload,
                                       attempt=self._attempts[ident]))
        return deliveries

    def ack(self, key: Hashable, seq: int) -> None:
        """确认一条 in-flight 消息完成。只有 ack 才推进完成状态。"""
        ks = self._keys.get(key)
        if ks is None or ks.inflight is None or ks.inflight.msg.seq != seq:
            raise ValueError(f"({key!r}, {seq}) 不在处理中，无法确认")
        ks.inflight = None
        ks.acked_unabsorbed.add(seq)
        ks.completed[seq] = _Completion(
            seq=seq, finished_at=self.clock(),
            attempts=self._attempts.get((key, seq), 1))
        self._absorb(ks)

    def consumer_crash(self) -> None:
        """模拟消费者崩溃：所有 in-flight 消息重新排队，等待重放。"""
        for ks in self._keys.values():
            if ks.inflight is not None:
                # in-flight 的 seq 一定小于所有 pending，直接放回队首
                ks.pending.appendleft(ks.inflight)
                ks.inflight = None

    def skip(self, key: Hashable, seq: int) -> None:
        """永久跳过一条待派发/在处理的消息（毒消息、打破死环）。

        跳过不等于完成：依赖它的消息将永远阻塞并报告"已被跳过"，
        is_completed() 对它返回 False。跳过记录永久保留，gc 不清。
        """
        ks = self._keys.get(key)
        if ks is None:
            raise ValueError(f"键 {key!r} 不存在")
        if seq in ks.skipped:
            raise ValueError(f"({key!r}, {seq}) 已被跳过")
        if seq <= ks.watermark:
            raise ValueError(f"({key!r}, {seq}) 已了结，无法跳过")
        if ks.inflight is not None and ks.inflight.msg.seq == seq:
            ks.inflight = None
        else:
            entry = next((e for e in ks.pending if e.msg.seq == seq), None)
            if entry is None:
                raise ValueError(f"({key!r}, {seq}) 不存在或已了结")
            ks.pending.remove(entry)
        ks.skipped.add(seq)
        self._absorb(ks)

    def gc(self) -> None:
        """保留期清理：丢弃过期的完成明细。高水位与跳过集合永久保留。"""
        now = self.clock()
        for ks in self._keys.values():
            ks.completed = {s: c for s, c in ks.completed.items()
                            if now - c.finished_at <= self.retention}

    # ---------------------------------------------------------------- 查询侧

    def check_dep(self, key: Hashable, seq: int) -> DepCheck:
        """检查一个依赖目标的状态，给出人可读的原因。"""
        ks = self._keys.get(key)
        if ks is None:
            return DepCheck(DepStatus.PENDING,
                            f"依赖 ({key!r}, {seq})：键尚未出现，消息未提交")
        if seq in ks.skipped:
            return DepCheck(DepStatus.SKIPPED,
                            f"依赖 ({key!r}, {seq})：已被跳过，永远不会完成")
        if seq <= ks.watermark:
            if seq in ks.completed:
                return DepCheck(DepStatus.SATISFIED,
                                f"依赖 ({key!r}, {seq})：已完成")
            return DepCheck(DepStatus.SATISFIED,
                            f"依赖 ({key!r}, {seq})：已完成"
                            f"（高水位确认，明细已过保留期）")
        if ks.inflight is not None and ks.inflight.msg.seq == seq:
            n = self._attempts.get((key, seq), 1)
            return DepCheck(DepStatus.PENDING,
                            f"依赖 ({key!r}, {seq})：正在处理（第 {n} 次投递）")
        if any(e.msg.seq == seq for e in ks.pending):
            return DepCheck(DepStatus.PENDING,
                            f"依赖 ({key!r}, {seq})：已入队，等待派发")
        if seq >= ks.next_submit:
            return DepCheck(DepStatus.PENDING,
                            f"依赖 ({key!r}, {seq})：尚未提交")
        # 不可达：seq 连续提交，[watermark+1, next_submit) 必为
        # inflight / pending / skipped 之一，上面均已覆盖。
        raise AssertionError(f"无法确定依赖状态：({key!r}, {seq})")

    def is_completed(self, key: Hashable, seq: int) -> bool:
        """真正的完成判定：被跳过的 seq 永远返回 False。"""
        ks = self._keys.get(key)
        return (ks is not None and seq <= ks.watermark
                and seq not in ks.skipped)

    def completed_record(self, key: Hashable, seq: int) -> _Completion | None:
        """完成明细（可能已被 gc 按保留期清除）。"""
        ks = self._keys.get(key)
        return ks.completed.get(seq) if ks else None

    def key_status(self, key: Hashable) -> KeyStatus:
        ks = self._keys.get(key)
        if ks is None:
            raise ValueError(f"键 {key!r} 不存在")
        return KeyStatus(
            key=key, base=ks.base, resolved_up_to=ks.watermark,
            skipped=tuple(sorted(ks.skipped)),
            inflight=ks.inflight.msg.seq if ks.inflight else None,
            pending=tuple(e.msg.seq for e in ks.pending),
            retained_completions=tuple(sorted(ks.completed)))

    def blocking_report(self) -> BlockingReport:
        """输出每条待派发消息的阻塞原因，并检测跨键依赖环。"""
        graph: dict[tuple, set] = {}
        reasons: dict[tuple, list] = {}

        def node_reasons(node):
            graph.setdefault(node, set())
            return reasons.setdefault(node, [])

        # 1) 同键有序边 + 依赖边
        for ks in self._keys.values():
            pend = list(ks.pending)
            for i, e in enumerate(pend):
                node = (e.msg.key, e.msg.seq)
                r = node_reasons(node)
                if i > 0:
                    prev = pend[i - 1].msg
                    graph[node].add((prev.key, prev.seq))
                    r.append(f"同键有序：排在 ({prev.key!r}, {prev.seq}) 之后")
                elif ks.inflight is not None:
                    r.append(f"同键有序：等待 ({e.msg.key!r}, "
                             f"{ks.inflight.msg.seq}) 确认完成")
                for d in e.deps:
                    chk = self.check_dep(d.key, d.seq)
                    if chk.status is DepStatus.SATISFIED:
                        continue
                    r.append(chk.reason)
                    # 只有"目标仍在 pending"的依赖才构成等待图的边；
                    # 在处理/未提交/已跳过都不会形成环。
                    tgt = self._keys.get(d.key)
                    if (chk.status is DepStatus.PENDING and tgt is not None
                            and any(x.msg.seq == d.seq for x in tgt.pending)):
                        graph[node].add((d.key, d.seq))

        # 2) 全批等待：第一条依赖未满足的队首堵住其后所有消息
        halt_node, halt_arrival = None, None
        if self.mode is Mode.BLOCK_ALL:
            for ks in self._scannable_heads():
                head = ks.pending[0]
                if any(self.check_dep(d.key, d.seq).status is not DepStatus.SATISFIED
                       for d in head.deps):
                    halt_node = (head.msg.key, head.msg.seq)
                    halt_arrival = head.arrival
                    break
            if halt_node is not None:
                for ks in self._keys.values():
                    for e in ks.pending:
                        node = (e.msg.key, e.msg.seq)
                        if node != halt_node and e.arrival > halt_arrival:
                            graph[node].add(halt_node)
                            node_reasons(node).append(
                                f"全批等待：被 ({halt_node[0]!r}, {halt_node[1]})"
                                f" 的全局停顿堵住")

        # 3) 环检测（Tarjan SCC）
        cycles = [self._cycle_path(scc, graph)
                  for scc in _tarjan_scc(graph)
                  if len(scc) > 1 or scc[0] in graph.get(scc[0], ())]
        in_cycle = {n for cyc in cycles for n in cyc}

        # 4) 汇总
        blocked, ready = [], []
        ready_nodes = self._ready_heads()
        for ks in self._keys.values():
            for e in ks.pending:
                node = (e.msg.key, e.msg.seq)
                if node in ready_nodes:
                    ready.append(node)
                elif reasons.get(node):
                    blocked.append(BlockedMessage(
                        key=e.msg.key, seq=e.msg.seq,
                        reasons=tuple(reasons[node]),
                        in_cycle=node in in_cycle))
        blocked.sort(key=lambda b: (str(b.key), b.seq))
        return BlockingReport(mode=self.mode, blocked=tuple(blocked),
                              ready=tuple(sorted(ready, key=str)),
                              cycles=tuple(cycles))

    # ---------------------------------------------------------------- 内部

    def _scannable_heads(self) -> list[_KeyState]:
        """有空位（无 in-flight）且有 pending 的键，按队首到达序排序。"""
        return sorted(
            (ks for ks in self._keys.values()
             if ks.pending and ks.inflight is None),
            key=lambda ks: ks.pending[0].arrival)

    def _ready_heads(self) -> set:
        """下一趟 dispatch 会投出的队首（用于报告"可派发"）。"""
        ready = set()
        for ks in self._scannable_heads():
            head = ks.pending[0]
            unmet = any(self.check_dep(d.key, d.seq).status
                        is not DepStatus.SATISFIED for d in head.deps)
            if unmet:
                if self.mode is Mode.BLOCK_ALL:
                    break
                continue
            ready.add((head.msg.key, head.msg.seq))
        return ready

    def _absorb(self, ks: _KeyState) -> None:
        """把连续已了结（ack 或 skip）的 seq 并入高水位。"""
        nxt = ks.watermark + 1
        while nxt in ks.skipped or nxt in ks.acked_unabsorbed:
            ks.acked_unabsorbed.discard(nxt)
            ks.watermark = nxt
            nxt += 1

    @staticmethod
    def _cycle_path(scc: list, graph: dict) -> tuple:
        """在一个强连通分量里走出一条环路径，用于展示。"""
        members = set(scc)
        start = scc[0]
        path = [start]
        cur = start
        while True:
            nxt = next((n for n in graph.get(cur, ()) if n in members), None)
            if nxt is None or nxt == start or len(path) > len(members):
                break
            path.append(nxt)
            cur = nxt
        path.append(start)
        return tuple(path)


def _tarjan_scc(graph: dict) -> list[list]:
    """迭代版 Tarjan，返回所有强连通分量（节点列表）。"""
    index_of: dict = {}
    lowlink: dict = {}
    on_stack: set = set()
    stack: list = []
    sccs: list[list] = []
    counter = 0

    for root in list(graph):
        if root in index_of:
            continue
        index_of[root] = lowlink[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        call = [(root, iter(graph.get(root, ())))]
        while call:
            node, it = call[-1]
            descended = False
            for nxt in it:
                if nxt not in index_of:
                    index_of[nxt] = lowlink[nxt] = counter
                    counter += 1
                    stack.append(nxt)
                    on_stack.add(nxt)
                    call.append((nxt, iter(graph.get(nxt, ()))))
                    descended = True
                    break
                if nxt in on_stack:
                    lowlink[node] = min(lowlink[node], index_of[nxt])
            if descended:
                continue
            call.pop()
            if call:
                parent = call[-1][0]
                lowlink[parent] = min(lowlink[parent], lowlink[node])
            if lowlink[node] == index_of[node]:
                scc = []
                while True:
                    w = stack.pop()
                    on_stack.discard(w)
                    scc.append(w)
                    if w == node:
                        break
                sccs.append(scc)
    return sccs


def demo() -> None:
    """三个验证场景：跨键环、依赖已过保留期、消费者崩溃后的重放。"""
    from textwrap import indent

    print("=" * 70)
    print("场景 1：跨键环（A.1 等 B.1，B.1 等 A.1），两种模式对比")
    print("=" * 70)
    for mode in (Mode.BLOCK_ALL, Mode.BLOCK_KEY):
        b = Broker(mode=mode)
        b.submit(Message("A", 1, deps=[("B", 1)]))
        b.submit(Message("B", 1, deps=[("A", 1)]))
        b.submit(Message("C", 1, payload="无关键"))
        got = b.dispatch()
        print(f"\n[{mode.value}] 首轮派发：{[(d.key, d.seq) for d in got]}")
        print(indent(str(b.blocking_report()), "  "))
        print("  → 运维跳过 ('A', 1) 打破死环……")
        b.skip("A", 1)
        print(indent(str(b.blocking_report()), "  "))
        print(f"  is_completed('A',1) = {b.is_completed('A', 1)}  "
              f"（跳过不等于完成，('B',1) 的依赖不会被误报为已满足）")

    print()
    print("=" * 70)
    print("场景 2：依赖已过保留期（高水位确认完成；跳过记录永久保留）")
    print("=" * 70)
    t = [0.0]
    b = Broker(retention=10.0, clock=lambda: t[0])
    b.submit(Message("B", 1))
    b.submit(Message("B", 2))
    for d in b.dispatch():
        b.ack(d.key, d.seq)          # B.1 完成
    for d in b.dispatch():
        b.ack(d.key, d.seq)          # B.2 完成
    t[0] += 100.0
    b.gc()                            # 完成明细过保留期被清理
    print(f"gc 后 B 的完成明细：{b.key_status('B').retained_completions}（已清理）")
    chk = b.check_dep("B", 1)
    print(f"check_dep('B',1)：{chk.status.value} — {chk.reason}")
    b.submit(Message("A", 1, deps=[("B", 1)]))
    print(f"依赖已过保留期的 ('A',1) 可派发："
          f"{[(d.key, d.seq) for d in b.dispatch()]}")

    print()
    print("=" * 70)
    print("场景 3：消费者崩溃重放 + 毒消息跳过，后继不误报完成")
    print("=" * 70)
    b = Broker()
    for i, p in enumerate(["ok", "poison", "ok"], 1):
        b.submit(Message("K", i, payload=p))
    b.submit(Message("D", 1, deps=[("K", 2)]))   # 依赖毒消息
    d = b.dispatch()
    print(f"首轮派发：{[(x.key, x.seq, x.attempt) for x in d]}")
    b.consumer_crash()                            # 未 ack 就崩溃
    d = b.dispatch()
    print(f"崩溃后重放：{[(x.key, x.seq, x.attempt, x.redelivered) for x in d]}")
    print(f"重放期间 check_dep('K',1)：{b.check_dep('K', 1).status.value}"
          f"（未 ack 不算完成）")
    b.ack("K", 1)
    b.dispatch()                                  # 投出 K.2（毒）
    b.consumer_crash()                            # 消费者被毒消息搞崩
    b.dispatch()                                  # 重投 K.2
    b.consumer_crash()                            # 再次崩溃
    print("K.2 两次导致崩溃，运维判定毒消息并跳过")
    b.skip("K", 2)
    d = b.dispatch()
    print(f"跳过后派发：{[(x.key, x.seq) for x in d]}")
    b.ack("K", 3)
    st = b.key_status("K")
    print(f"键 K 状态：已完成={st.completed_seqs}，已跳过={st.skipped}，"
          f"高水位={st.resolved_up_to}")
    print(f"is_completed('K',2) = {b.is_completed('K', 2)}"
          f"（跳过的 K.2 不会被误报完成）")
    print(indent(str(b.blocking_report()), "  "))


if __name__ == "__main__":
    demo()
