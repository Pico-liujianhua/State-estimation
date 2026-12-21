import tkinter as tk
from tkinter import ttk
from collections import deque
import math
import time

BG, WHITE, INK, MUTED = '#edf2f8','#ffffff','#162e47','#567087'
NAV, PANEL, MINT, BLUE = '#10253c','#203d58','#5ce6c6','#1967dc'
COLORS = ('#2266e2','#049a83','#e66b29','#8c56dc','#d23f78','#3687a3')
FIELDS = {'imu':{'角速度':'gyro','加速度':'acc','四元数':'quat'},
          'motor':{'关节位置':'q','关节速度':'dq','关节力矩':'tau'},
          'joy':{'摇杆':'axes','按键':'buttons'}}
UNITS = {'gyro':'rad/s','acc':'m/s²','q':'rad','dq':'rad/s','tau':'N·m'}

def frame(p,bg=None,**kw):
    return tk.Frame(p,bg=bg or p['bg'],**kw)

def pack(w,side='top',**kw):
    w.pack(side=side,**kw)
    return w

def label(p,text,fg=INK,size=14,bold=False,**kw):
    return tk.Label(p,text=text,bg=p['bg'],fg=fg,anchor='w',bd=0,
                    font=('Microsoft YaHei UI',-size,'bold' if bold else 'normal'),**kw)

def btn(p,text,cmd,bg=PANEL,fg=WHITE,**kw):
    b=tk.Button(p,text=text,command=cmd,bd=0,highlightthickness=0,pady=6,padx=9,
                font=('Microsoft YaHei UI',-14,'bold'),bg=bg,fg=fg,cursor='hand2',
                disabledforeground='#839bb3',activebackground='#b5e9df',activeforeground=INK,**kw)
    hover='#2d5070' if bg==PANEL else '#45d5b2' if bg==MINT else '#d7e5fa'
    b.bind('<Enter>',lambda e:b.config(bg=hover) if b['state']=='normal' else None)
    b.bind('<Leave>',lambda e:b.config(bg=bg))
    return b

def combo(p,items,var,width):
    return ttk.Combobox(p,values=items,textvariable=var,state='readonly',width=width,
                        font=('Microsoft YaHei UI',-14))

class Scope:
    def __init__(self,parent,kind):
        self.kind=kind
        self.data=deque(maxlen=30000)
        self.card=pack(frame(parent,WHITE),fill='both',expand=True,pady=5)
        header=pack(frame(self.card),fill='x',padx=18,pady=(10,0))
        title='惯性测量' if kind=='imu' else '电机与遥控器'
        pack(label(header,title,INK,17,True),'left')
        self.options={v:(k,f) for k in (['imu'] if kind=='imu' else ['motor','joy'])
                      for v,f in FIELDS[k].items()}
        self.choice=tk.StringVar(value=next(iter(self.options)))
        pack(combo(header,list(self.options),self.choice,10),'left',padx=12)
        self.unit=pack(label(header,'',MUTED,13),'left')
        self.page=0
        self.next=pack(btn(header,'›',lambda:self.move(1),BG,INK),'right')
        self.pageinfo=pack(label(header,'',MUTED,13),'right',padx=6)
        self.prev=pack(btn(header,'‹',lambda:self.move(-1),BG,INK),'right')
        self.legend=pack(frame(self.card),fill='x',padx=14,pady=3)
        self.labels=[]
        for i,c in enumerate(COLORS):
            w=pack(label(self.legend,'',c,13,True,cursor='hand2'),'left',padx=5)
            w.bind('<Enter>',lambda e,item=w:self.unit.config(text=getattr(item,'detail','')))
            w.bind('<Leave>',lambda e:self.unit.config(text=UNITS.get(self.field,'')))
            w.bind('<Button-1>',lambda e,j=i:self.toggle(j))
            self.labels.append(w)
        self.canvas=pack(tk.Canvas(self.card,bg=WHITE,highlightthickness=0,height=110,width=400),
                         fill='both',expand=True,padx=12,pady=(0,5))
        self.choice.trace_add('write',self.reset)
        self.reset()

    def reset(self,*args):
        self.page=0
        self.hidden=set()
        self.selected,self.field=self.options[self.choice.get()]
        self.unit.config(text=UNITS.get(self.field,''))

    def move(self,step):
        self.page=max(0,self.page+step)
        self.hidden.clear()

    def toggle(self,j):
        self.hidden.symmetric_difference_update({j})

    def draw(self,latest,end,span):
        c=self.canvas
        c.delete('all')
        x0,x1,y0,y1=60,c.winfo_width()-20,10,c.winfo_height()-26
        if x1<100 or y1<35:
            return
        obj=latest.get(self.selected,{})
        field=self.field
        values=obj.get(field,[])
        pages=max(1,(len(values)+5)//6)
        self.page=min(self.page,pages-1)
        self.pageinfo.config(text=f'{self.page+1} / {pages}')
        self.prev.config(state='normal' if self.page else 'disabled')
        self.next.config(state='normal' if self.page+1<pages else 'disabled')
        lines={}
        indices=obj.get(field+'_indices',[])
        names=obj.get('motor_names',[])
        for j,w in enumerate(self.labels):
            i=self.page*6+j
            if i>=len(values):
                w.detail=''
                w.config(text='')
                continue
            idx=indices[i] if i<len(indices) else i
            name=f'#{idx}'
            if field in ('gyro','acc') and i<3:
                name='XYZ'[i]
            elif idx<len(names) and names[idx]:
                name=names[idx]
            w.detail=f'{name}  {UNITS.get(field,"")}'
            limit=max(3,min(16,int((x1-55)/max(1,min(6,len(values)))/8)-9))
            if len(name)>limit:
                name=f'#{idx}'
            on=j not in self.hidden
            w.config(text=f'{"●" if on else "○"} {name}  {values[i]:.2f}',fg=COLORS[j] if on else MUTED)
            if on:
                lines[i]=[]
        low,high=math.inf,-math.inf
        for t,row in reversed(self.data):
            if t<end-span:
                break
            if row['kind']!=self.selected:
                continue
            a=row[field]
            for i,points in lines.items():
                if i<len(a) and math.isfinite(a[i]):
                    v=a[i]
                    points.append((t,v))
                    low=min(low,v)
                    high=max(high,v)
        def text(x,y,s,anchor='center'):
            c.create_text(x,y,text=s,fill=MUTED,font=('Consolas',-12),anchor=anchor)
        for i in range(6):
            x=x0+(x1-x0)*i/5
            c.create_line(x,y0,x,y1,fill='#edf2f7',dash=(3,4))
            text(x,y1+14,f'{(i-5)*span/5:g}s')
        if low>high:
            text((x0+x1)/2,(y0+y1)/2,'暂无该通道数据' if not values else '点击图例显示通道')
            return
        margin=max(.001,(high-low)*.1)
        low-=margin
        high+=margin
        for i in range(5):
            y=y0+(y1-y0)*i/4
            c.create_line(x0,y,x1,y,fill='#e2ebf4')
            text(x0-8,y,f'{high-(high-low)*i/4:.3g}','e')
        for i,points in lines.items():
            color=COLORS[i%6]
            coords=[]
            last=None
            for t,v in points:
                if last is not None and last-t>.25:
                    if len(coords)>=4:
                        c.create_line(coords,fill=color,width=2)
                    coords=[]
                x=x1-(end-t)/span*(x1-x0)
                y=y0+(high-v)/(high-low)*(y1-y0)
                if last is None:
                    c.create_oval(x-3,y-3,x+3,y+3,fill=color,outline=WHITE)
                coords.extend((x,y))
                last=t
            if len(coords)>=4:
                c.create_line(coords,fill=color,width=2)


class Dashboard:
    def build(self):
        root=self.root
        root.title('LegRA Field   /   TRON1 · TRON2 数据采集')
        root.geometry(f'{min(1360,root.winfo_screenwidth()-40)}x{min(810,root.winfo_screenheight()-88)}')
        root.minsize(1040,660)
        root.configure(bg=BG)
        style=ttk.Style()
        style.theme_use('clam')
        style.configure('TCombobox',padding=5,arrowsize=12,bordercolor='#dce7f3')
        style.map('TCombobox',fieldbackground=[('readonly','#f2f6fc')],foreground=[('readonly',INK)])
        root.option_add('*TCombobox*Listbox.font','{Microsoft YaHei UI} 10')
        side=pack(frame(root,NAV,width=266),'left',fill='y')
        side.pack_propagate(False)
        bar=pack(frame(side),fill='x',padx=20,pady=(20,14))
        icon=pack(tk.Canvas(bar,width=38,height=40,bg=NAV,highlightthickness=0),'left')
        icon.create_line(0,23,8,23,13,10,20,33,26,16,30,23,37,23,width=3,fill=MINT,joinstyle='round')
        pack(label(bar,'LegRA',WHITE,25,True),'left',padx=7)
        pack(label(bar,'FIELD',MINT,14,True),'left')
        def heading(s):
            pack(label(side,s,'#aac0d4',13,True),fill='x',padx=21,pady=(11,6))
        def full(w):
            return pack(w,fill='x',padx=20,pady=4)
        def pair():
            return pack(frame(side),fill='x',padx=20,pady=4)
        heading('机器人型号')
        self.model=tk.StringVar(value='TRON1')
        bar=pair()
        self.models=[]
        for model in ('TRON1','TRON2'):
            w=tk.Radiobutton(bar,text=model,variable=self.model,value=model,indicatoron=False,
                             selectcolor=MINT,bg=PANEL,fg=INK,activebackground=MINT,
                             font=('Segoe UI',-16,'bold'),bd=0,pady=7,cursor='hand2',
                             command=self.select_model)
            self.models.append(pack(w,'left',fill='x',expand=True,padx=1))
        heading('机器人 IP')
        self.address=full(tk.Entry(side,textvariable=self.ip,font=('Consolas',-17),
                                   relief='flat',bg=PANEL,fg=WHITE,insertbackground=WHITE,
                                   disabledbackground=PANEL,disabledforeground='#b4c7dc'))
        self.address.pack_configure(ipady=6)
        self.connect=full(btn(side,'连接机器人',lambda:self.start(None),MINT,NAV))
        bar=pair()
        self.demo=pack(btn(bar,'本地演示',lambda:self.start(self.demo_path)),'left',expand=True,fill='x',padx=1)
        self.play=pack(btn(bar,'回放记录',self.choose),'left',expand=True,fill='x',padx=1)
        full(frame(side,'#31475e',height=1)).pack_configure(pady=(15,3))
        heading('采集场景')
        self.scene_box=full(combo(side,('平地','上楼','下楼','斜坡','混合'),self.scene,14))
        self.scene_box.config(state='normal')
        self.rec=full(btn(side,'●   开始采集',self.record,BLUE))
        self.rec.config(state='disabled',disabledforeground='#c0d8ff')
        self.finish=full(btn(side,'■   保存并停止',self.save))
        self.finish.config(state='disabled')
        self.dirbtn=full(btn(side,'选择存储目录',self.directory))
        bar=pair()
        pack(label(bar,'四元数顺序','#c6d9ed',13),'left')
        self.order_box=pack(combo(bar,['xyzw','wxyz'],self.order,7),'right')
        bar=pair()
        self.predict_button=pack(btn(bar,'实时预测',self.forecast,MINT,NAV),'left',expand=True,fill='x',padx=1)
        pack(btn(bar,'实验评估',self.studio),'left',expand=True,fill='x',padx=1)
        main=pack(frame(root),'left',expand=True,fill='both',padx=21,pady=12)
        bar=pack(frame(main),fill='x',pady=(0,6))
        pack(label(bar,'实时监测',INK,23,True),'left')
        self.badge=pack(label(bar,'',BLUE,14,True),'left',padx=14)
        pack(btn(bar,'质量报告',self.show_report,WHITE,BLUE),'right',padx=(6,0))
        self.cal_btn=pack(btn(bar,'静止标定',self.calibrate,WHITE,BLUE),'right',padx=6)
        self.span=tk.StringVar(value='5 s')
        pack(combo(bar,['2 s','5 s','10 s'],self.span,6),'right')
        pack(label(bar,'时间窗口',MUTED,13),'right',padx=9)
        bar=pack(frame(main),fill='x',pady=3)
        self.stats=[]
        for i,title in enumerate(('IMU 频率','电机频率','队列丢弃','录制时长')):
            pane=pack(frame(bar,WHITE),'left',fill='both',expand=True,padx=(0,8 if i<3 else 0))
            pack(label(pane,title,MUTED,13),'left',padx=(12,4),pady=12)
            self.stats.append(pack(label(pane,'—',INK,18,True,width=8),'left',padx=3))
        pack(label(main,'',MUTED,13,textvariable=self.notice),'bottom',fill='x',pady=(5,0))
        bar=pack(frame(main),'bottom',fill='x',pady=3)
        for i,mark in enumerate(self.marks,1):
            pack(btn(bar,f'F{i}  {mark}',lambda m=mark:self.mark(m),WHITE,INK),'left',
                 fill='x',expand=True,padx=2)
            root.bind(f'<F{i}>',lambda ev,m=mark:self.mark(m))
        pack(label(main,'',MUTED,14,textvariable=self.status),fill='x',pady=3)
        self.quality_line=pack(label(main,'连接或回放后显示双流间隔与窗口完整率',BLUE,13,True),fill='x',pady=(0,3))
        self.scopes=[Scope(main,k) for k in ('imu','motor')]
        self.end=0
        self.select_model()
        root.after(100,self.refresh)

    def select_model(self):
        for w in self.models:
            color=INK if w['text']==self.model.get() else WHITE
            w.config(fg=color,disabledforeground=color)
        if not self.process:
            self.badge.config(text=self.model.get()+'   /   未连接')
            if hasattr(self,'active_model'):
                self.badge.config(text='未连接  ·  上次 '+self.active_model)

    def controls(self):
        live=bool(self.process)
        self.order_box.config(state='disabled' if live else 'readonly')
        self.connect.config(text='断开连接' if live else '连接机器人',
                            command=self.disconnect if live else lambda:self.start(None))
        for w in self.models+[self.address,self.demo,self.play]:
            w.config(state='disabled' if live else 'normal')
        self.finish.config(state='normal' if self.session else 'disabled')
        self.dirbtn.config(state='disabled' if self.session else 'normal')
        self.scene_box.config(state='disabled' if self.session else 'normal')

    def ingest(self,obj):
        t=obj['mono_ns']/1e9
        self.end=max(self.end,t)
        data=self.scopes[0 if obj['kind']=='imu' else 1].data
        data.append((t,obj))
        while data and data[0][0]<self.end-11:
            data.popleft()

    def refresh(self):
        self.root.after(100,self.refresh)
        if self.live_process and self.model_ready.is_set() and self.predict_button['text']=='加载模型…':
            self.predict_button.config(text='停止实时预测')
            if not self.session:
                self.notice.set('E10 已就绪  ·  仅 TRON1  /  upstairs1 折  /  seed 11')
        if self.live_process and not self.live_process.is_alive():
            self.end_forecast()
        now=time.monotonic()
        live=bool(self.process)
        if self.monitor:
            self.quality_line.config(text=('' if live else '上次  ')+self.monitor.status(),fg=BLUE if live and self.ready() else MUTED)
        if self.cal:
            elapsed=(getattr(self,'last',0)-(self.cal.start or 0))/1e9 if self.cal.start else 0
            self.cal_btn.config(text=f'标定 {max(0,5-elapsed):.1f}s',state='disabled')
        else:
            self.cal_btn.config(text='静止标定',state='normal')
        for i,k in enumerate(('imu','motor')):
            ok=live and now-self.seen.get(k,-10)<1
            self.stats[i].config(text=f'{self.hz[k]} Hz' if ok else '—')
        self.stats[2].config(text=str(self.drops.value) if live else '—')
        elapsed=int(now-self.started) if self.session else 0
        self.stats[3].config(text=f'{elapsed//60:02}:{elapsed%60:02}',fg='#db455d' if self.session else INK)
        end=self.end
        if live and self.seen:
            end+=max(0,now-max(self.seen.values()))
        for scope in self.scopes:
            scope.draw(self.latest,end,int(self.span.get().split()[0]))

