import time,traceback
from sync_field import Align
from stream import Stream

def compute(order,inputs,output,ready):
    try:
        net=Stream()
        sync=Align(order)
        if ready is not None:
            ready.set()
        output.put('等待连续 20 帧  ·  时间基准为电脑接收时刻')
        active=False
        while True:
            packet=inputs.get()
            if packet is None:
                output.put('数据源已停止  ·  保留最后一次结果')
                return
            if packet=='reset':
                net.reset()
                sync=Align(order)
                output.put('预测队列积压，已清空历史')
                active=False
                continue
            for row in sync.feed(packet):
                if row is None:
                    if active:
                        net.reset()
                        output.put('数据间隔超限  ·  等待重新积累 20 帧')
                    active=False
                    continue
                active=True
                t,_,_,x,q=row
                val=net.push(x,q)
                if val:
                    val['latency']=(time.perf_counter_ns()-t)/1e6
                    output.put(val)
    except Exception as exc:
        output.put('预测已停止  ·  '+str(exc))
        traceback.print_exc()

