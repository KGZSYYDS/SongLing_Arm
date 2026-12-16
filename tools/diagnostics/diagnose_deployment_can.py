"""Read raw CAN IDs from the saved follower ports; never send robot commands."""
from contextlib import closing
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT.parent/'piper_sdk'),str(ROOT/'piper_sdk')]
from piperx_toolkit.runtime.device_mapping import arm_pairs, load_device_settings
from piperx_toolkit.runtime.windows_candle import CandleBus
from piperx_toolkit.windows_can import adapter_on_port


def main():
    report={}
    for side,pair in arm_pairs(load_device_settings()).items():
        index,adapter=adapter_on_port(pair.port)
        ids={};kinds={}
        with closing(CandleBus(index,listening=False,device=adapter)) as bus:
            deadline=time.perf_counter()+3
            while time.perf_counter()<deadline:
                frame=bus.read()
                if frame is None:continue
                kind,address,payload,*_=frame
                kinds[kind]=kinds.get(kind,0)+1
                key=f'{kind}:0x{address:03X}'
                item=ids.setdefault(key,dict(count=0,first_data=payload.hex(' ')))
                item['count']+=1
                item['last_data']=payload.hex(' ')
        report[side]=dict(port=pair.port,kind_counts=kinds,ids=ids,robot_commands_sent=0)
    output=ROOT/'policies/openpi/reports/deployment_can_diagnosis.json'
    output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
