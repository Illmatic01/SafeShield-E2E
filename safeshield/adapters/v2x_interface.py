"""
safeshield/adapters/v2x_interface.py —— 低带宽语义 V2X 通信编解码器与弱网信道仿真

直接衔接“真实通信约束下的多车协同”研究积累：
- 不传耗费数十 Mbps 的原始图像/点云，而是将每个关键风险交通体量化压缩为【16 字节】语义风险帧
  (id: uint16, x/y/vx/vy: int16 定点量化, pos_std/type: uint8)，
  即使 20 辆车 @ 10Hz 广播也仅需 3.2 KB/s 极低带宽；
- 内置真实弱网丢包 + 随机抖动时延模拟，无缝对接 WorldlinePredictor 融合与盲区回退机制。
"""

import struct
from typing import List
import numpy as np

from safeshield.core.types import AgentState, V2XRiskPacket


_AGENT_STRUCT = struct.Struct("<HhhhhBBBB")  # 精确 14 字节/目标（2+2+2+2+2+1+1+1+1）
_TYPE_TO_CODE = {"vehicle": 0, "pedestrian": 1, "cyclist": 2, "virtual_occlusion": 3}
_CODE_TO_TYPE = {v: k for k, v in _TYPE_TO_CODE.items()}


class SemanticV2XCodec:
    """14 字节/目标的低带宽语义 V2X 压缩编解码器。"""

    @staticmethod
    def encode(agents: List[AgentState]) -> bytes:
        chunks = [struct.pack("<H", len(agents))]
        for ag in agents:
            qx = int(np.clip(round(ag.x * 50.0), -32767, 32767))       # 2cm 分辨率
            qy = int(np.clip(round(ag.y * 50.0), -32767, 32767))
            qvx = int(np.clip(round(ag.vx * 100.0), -32767, 32767))    # 1cm/s 分辨率
            qvy = int(np.clip(round(ag.vy * 100.0), -32767, 32767))
            ql = int(np.clip(round(ag.length * 20.0), 1, 255))
            qw = int(np.clip(round(ag.width * 20.0), 1, 255))
            qstd = int(np.clip(round(ag.pos_std * 100.0), 0, 255))
            tcode = _TYPE_TO_CODE.get(ag.agent_type, 0)
            chunks.append(_AGENT_STRUCT.pack(
                int(ag.agent_id) & 0xFFFF, qx, qy, qvx, qvy, ql, qw, qstd, tcode
            ))
        return b"".join(chunks)

    @staticmethod
    def decode(payload: bytes) -> List[AgentState]:
        if len(payload) < 2:
            return []
        (count,) = struct.unpack_from("<H", payload, 0)
        offset = 2
        agents: List[AgentState] = []
        for _ in range(count):
            if offset + _AGENT_STRUCT.size > len(payload):
                break
            aid, qx, qy, qvx, qvy, ql, qw, qstd, tcode = _AGENT_STRUCT.unpack_from(payload, offset)
            offset += _AGENT_STRUCT.size
            agents.append(AgentState(
                agent_id=aid,
                x=qx / 50.0,
                y=qy / 50.0,
                vx=qvx / 100.0,
                vy=qvy / 100.0,
                length=ql / 20.0,
                width=qw / 20.0,
                pos_std=qstd / 100.0,
                agent_type=_CODE_TO_TYPE.get(tcode, "vehicle"),
                source="v2x",
            ))
        return agents


class LowBandwidthV2XChannel:
    """模拟真实弱网通信信道（丢包 + 通信延迟 + 带宽统计）。"""

    def __init__(self, drop_prob: float = 0.25, mean_delay_sec: float = 0.12, seed: int = 0):
        self.drop_prob = drop_prob
        self.mean_delay_sec = mean_delay_sec
        self.rng = np.random.default_rng(seed)
        self.total_bytes_sent = 0

    def transmit(self, sender_id: int, timestamp: float, agents: List[AgentState]) -> V2XRiskPacket:
        raw = SemanticV2XCodec.encode(agents)
        self.total_bytes_sent += len(raw)
        dropped = bool(self.rng.random() < self.drop_prob)
        delay = float(max(0.02, self.rng.normal(self.mean_delay_sec, 0.03)))
        decoded = [] if dropped else SemanticV2XCodec.decode(raw)
        return V2XRiskPacket(
            sender_id=sender_id,
            timestamp=timestamp,
            comm_delay_sec=delay,
            packet_dropped=dropped,
            agents=decoded,
        )
