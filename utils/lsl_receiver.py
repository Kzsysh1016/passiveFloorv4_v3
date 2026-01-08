# lsl_receiver.py（修正版）

from pylsl import StreamInlet, resolve_streams
from typing import Dict, List, Any
import threading
import time
import numpy as np
import torch
import yaml
import os

class LSLReceiver:
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)

        self.stream_configs = cfg['lsl']['streams']
        self.channel_names = cfg['lsl']['channels']
        self.timeout = cfg['lsl'].get('timeout', 5.0)

        self.inlets = []
        self.stream_name_map = {}
        self.running = False
        self.thread = None
        #self.data_buffer = []
        self.data_buffer = {}

    def start(self):
        print(f"Resolving LSL streams...")
        streams = resolve_streams()
        for config in self.stream_configs:
            name = config['name']
            match = next((s for s in streams if s.name() == name), None)
            if match:
                inlet = StreamInlet(match)
                self.inlets.append(inlet)
                self.stream_name_map[inlet] = name
            else:
                raise RuntimeError(f"LSL stream {name} not found.")

        self.running = True
        self.thread = threading.Thread(target=self._receive_loop, daemon=True)
        self.thread.start()
        print("LSLReceiver started.")

    def _receive_loop(self):
        while self.running:
            for inlet in self.inlets:
                try:
                    sample, timestamp = inlet.pull_sample(timeout=0.0)
                    if sample is not None:

                        if len(sample) == 0 or any(s is None for s in sample):
                            continue  # 無効なデータは処理しない

                        name = self.stream_name_map[inlet]
                        data = {k: sample[i] for i, k in enumerate(self.channel_names)}
                        data['timestamp'] = timestamp
                        data['stream_name'] = name
                        #self.data_buffer.append(data)
                        self.data_buffer[name] = (timestamp, data)
                except Exception as e:
                    print(f"LSL receive error: {e}")
            time.sleep(0.005)

    def receive(self) -> List[Dict[str, Any]]:
        """
        buf = self.data_buffer[:]
        self.data_buffer.clear()
        return buf
        """
        return dict(self.data_buffer)
    
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
        for inlet in self.inlets:
            try:
                inlet.close_stream()
            except Exception:
                pass
        print("LSLReceiver stopped.")



# --- 変換 ---
from models.concrete_speaker_node import ConcreteSpeakerNode

def lsl_data_to_node(data: dict, node_id: int) -> ConcreteSpeakerNode:
    head = np.array([data.get(f"head_direction_{axis}", 0.0) for axis in "xyz"])
    body = np.array([data.get(f"body_direction_{axis}", 0.0) for axis in "xyz"])

    return ConcreteSpeakerNode(
        id=node_id,
        head_direction=torch.tensor(head, dtype=torch.float32),
        body_direction=torch.tensor(body, dtype=torch.float32),
        speech_state=float(data.get("speech_state", 0.0))
    )

def batch_to_nodes(data_list: list) -> List[ConcreteSpeakerNode]:
    return [lsl_data_to_node(d, node_id=i) for i, d in enumerate(data_list)]
