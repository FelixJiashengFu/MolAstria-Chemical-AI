"""Local Qt application. No web service or network connection is required."""
import sys, csv, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PySide6.QtCore import Qt,QTimer,QSize,QUrl,QRectF,QPointF
from PySide6.QtGui import (QAction,QColor,QFont,QFontDatabase,QKeySequence,QPainter,QPen,QPixmap,QDesktopServices,
                           QIcon,QPolygonF,QFontMetrics)
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QLabel,QVBoxLayout,QHBoxLayout,
    QPushButton,QLineEdit,QComboBox,QFileDialog,QFrame,QMessageBox,QScrollArea,QSizePolicy)
from .common import ROOT,ART,MODEL_DIR,load
from .cli import read_csv,write_csv
from .platform_utils import (available_device_options, default_save_dir, empty_accelerator_cache,
                             is_macos, is_windows, platform_summary, ui_font_families)

INK='#142f36'
TEAL='#00685e'
MUTED='#4b6469'
PAPER='#f2f5f4'
EXAMPLES={'香豆素':'O=c1ccc2ccccc2o1','咖啡因':'Cn1c(=O)c2c(ncn2C)n(C)c1=O',
          '环辛烷':'C1CCCCCCC1','香草醛':'COc1cc(C=O)ccc1O'}
NOTE='1.2 可能高估极难溶分子的溶解度。目标覆盖率为 90%。仅用 CPU 时推荐轻量模式。'
STYLE="""
QWidget {{color:#142f36; font-family:{fonts};font-size:14px;}}
QWidget#page,QScrollArea{{background:#f2f5f4;border:none;}}
QFrame#card {{background:white; border:1px solid #d6e1df;border-radius:16px;}}
QFrame#banner {{background:#103c40;border:0;border-radius:16px;}}
QFrame#banner QLabel {{background:transparent;}}
QLineEdit,QComboBox {{background:white;color:#142f36;border:1px solid #b2c4c1;border-radius:7px;
 padding:7px 10px; min-height:21px; selection-background-color:#00685e; selection-color:white;}}
QLineEdit:focus,QComboBox:focus {{border:2px solid #20857a;padding:6px 9px;}}
QComboBox QAbstractItemView {{background:white;color:#142f36;selection-background-color:#def3ed;selection-color:#11363c;}}
QPushButton {{background:white;color:#215953;border:1px solid #c2d4cf;
 font-weight:600;border-radius:8px;padding:7px 12px;min-height:20px;}}
QPushButton:hover {{background:#e4f4f0;border-color:#509f95;}}
QPushButton:pressed {{background:#ccebe4;}}
QPushButton#primary {{background:#00685e;color:white;border:1px solid #00685e;font-size:15px;padding:9px;}}
QPushButton#primary:hover {{background:#095b54;}}
QPushButton#chip {{border:none;background:#eef5f3;padding:5px 8px;font-size:13px;color:#215953;}}
QPushButton#chip:hover{{background:#d8efea;}}
QPushButton:disabled,QPushButton#primary:disabled {{color:#738c88;background:#e8efed;border:1px solid #dde8e5;}}
QToolTip {{color:white;background:#123b40;padding:5px;}}
""".format(fonts=ui_font_families())

def text(s,size=14,color=INK,bold=False,wrap=False):
    w=QLabel(s)
    w.setTextFormat(Qt.PlainText)
    w.setStyleSheet(f'font-size:{size}px;color:{color};font-weight:{650 if bold else 400};background:transparent;')
    w.setWordWrap(wrap)
    if wrap:w.setMinimumWidth(55)
    return w

def box(horizontal=False,gap=10,margins=(0,0,0,0)):
    p=(QHBoxLayout if horizontal else QVBoxLayout)()
    p.setContentsMargins(*margins)
    p.setSpacing(gap)
    return p

def card(name='card',gap=10,pad=22):
    f=QFrame()
    f.setObjectName(name)
    p=box(gap=gap,margins=(pad,pad,pad,pad))
    f.setLayout(p)
    return f,p

def button(label,func,name=''):
    b=QPushButton(label)
    b.setObjectName(name)
    b.setCursor(Qt.PointingHandCursor)
    b.clicked.connect(func)
    return b

def rule():
    line=QFrame()
    line.setFixedHeight(1)
    line.setStyleSheet('background:#dfebe8;')
    return line

def brand(size=96, dpr=2):
    px=int(round(size*dpr))
    pm=QPixmap(px,px)
    pm.fill(Qt.transparent)
    p=QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    s=px/96.0
    p.scale(s,s)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(TEAL))
    p.drawRoundedRect(0,0,96,96,24,24)
    points=[QPointF(21,57),QPointF(43,26),QPointF(72,43),QPointF(54,72)]
    p.setPen(QPen(QColor('#d9f4eb'),5))
    p.drawPolygon(QPolygonF(points))
    p.setPen(Qt.NoPen)
    for i,pt in enumerate(points):
        p.setBrush(QColor('#ffc781' if i==1 else '#fafefa'))
        p.drawEllipse(pt,8,8)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm

def draw(s,w,h,dpr=2):
    from rdkit import Chem,rdBase
    from rdkit.Chem.Draw import rdMolDraw2D
    if not s or len(s)>1200:return QPixmap()
    with rdBase.BlockLogs():mol=Chem.MolFromSmiles(s.strip())
    if mol is None or not 1<=mol.GetNumHeavyAtoms()<=70:return QPixmap()
    scale=max(2,int(round(dpr)))
    painter=rdMolDraw2D.MolDraw2DCairo(w*scale,h*scale)
    op=painter.drawOptions()
    op.bondLineWidth=(3 if h>100 else 2)*(scale/2)
    op.setBackgroundColour((1,1,1))
    op.padding=.08
    op.addAtomIndices=False
    op.maxFontSize=int((38 if h>100 else 17)*(scale/2))
    painter.DrawMolecule(mol)
    painter.FinishDrawing()
    px=QPixmap()
    px.loadFromData(painter.GetDrawingText(),'PNG')
    px.setDevicePixelRatio(scale)
    return px

class Interval(QWidget):
    def __init__(self):
        super().__init__()
        self.values=None
        self.setMinimumHeight(52)
        self.setToolTip('圆点为预测值，横线表示校准后的区间。刻度为 log₁₀(mol/L)。')
    def paintEvent(self,event):
        import math
        if not self.values:return
        lo,v,hi=self.values
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing)
        a=min(-8,math.floor(lo));b=max(2,math.ceil(hi))
        left=18;right=self.width()-18; y=19
        def x(val):return left+(val-a)*(right-left)/(b-a)
        p.setPen(QPen(QColor('#618080'),2))
        p.drawLine(left,y,right,y)
        font=p.font();font.setPixelSize(12);p.setFont(font)
        for k in range(a,b+1,max(1,math.ceil((b-a)/8))):
            p.setPen(QPen(QColor('#89a8a4'),1.4));p.drawLine(QPointF(x(k),y+6),QPointF(x(k),y+10))
            p.setPen(QColor('#dbedeb'))
            p.drawText(QRectF(x(k)-19,y+13,38,22),Qt.AlignCenter,str(k))
        p.setPen(QPen(QColor('#79ded0'),7,Qt.SolidLine,Qt.RoundCap))
        p.drawLine(QPointF(x(lo),y),QPointF(x(hi),y))
        p.setBrush(QColor('#ffc781'));p.setPen(QPen(QColor('#103c40'),3))
        p.drawEllipse(QPointF(x(v),y),9,9)
        p.end()

class Neighbor(QWidget):
    def __init__(self):
        super().__init__()
        row=box(True,12);self.setLayout(row)
        self.pic=QLabel();self.pic.setFixedSize(84,48);self.pic.setAlignment(Qt.AlignCenter)
        row.addWidget(self.pic)
        info=box(gap=3)
        self.smiles=text('',13,INK,True)
        self.smiles.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Preferred)
        self.smiles.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.origin=text('',12,MUTED)
        info.addWidget(self.smiles);info.addWidget(self.origin)
        row.addLayout(info,1)
        self.sim=text('',14,TEAL,True);self.sim.setFixedWidth(81)
        self.measurement=text('',15,INK,True);self.measurement.setFixedWidth(64)
        self.measurement.setAlignment(Qt.AlignRight|Qt.AlignVCenter)
        row.addWidget(self.sim);row.addWidget(self.measurement)
        self.s=''
    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.elide()
    def elide(self):
        self.smiles.setText(QFontMetrics(self.smiles.font()).elidedText(self.s,Qt.ElideMiddle,max(10,self.smiles.width()-3)))
    def fill(self,d):
        self.s=d['smiles']
        self.pic.setPixmap(draw(self.s,84,47,self.devicePixelRatioF()))
        self.smiles.setToolTip(self.s)
        self.elide()
        ref=f"测量 ID {d['line']}" if 'activity_ids' in d else f"第 {d['line']} 行"
        self.origin.setText(f"{d.get('source','AqSolDBc')}  ·  {ref}"+('  ·  需复核' if d.get('unit_review') else ''))
        self.origin.setToolTip(d.get('assays','')+('   pH '+str(d['pH']) if d.get('pH') else ''))
        self.sim.setText(f"{d['tanimoto']:.3f}")
        self.measurement.setText(f"{d['logS']:.2f}")

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        if is_windows() and 'Microsoft YaHei UI' not in QFontDatabase.families():
            for font in ('msyh.ttc','msyhbd.ttc','arial.ttf','seguisym.ttf'):
                p=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/font
                if p.is_file():QFontDatabase.addApplicationFont(str(p))
        self.setWindowTitle('MolAstria Chemical AI   ·   水溶解度预测')
        logo=brand(96,2)
        self.setWindowIcon(QIcon(logo))
        self.setStyleSheet(STYLE)
        self.resize(1080,790)
        self.setMinimumSize(860,625)
        area=QScrollArea()
        area.setWidgetResizable(True)
        self.setCentralWidget(area)
        page=QWidget()
        page.setObjectName('page')
        area.setWidget(page)
        layout=box(gap=9,margins=(24,10,24,10));page.setLayout(layout)
        top=box(True,12)
        icon=QLabel();icon.setPixmap(brand(40,2))
        top.addWidget(icon);top.addWidget(text('MolAstria',24,INK,True))
        top.addWidget(text('Chemical AI',16,TEAL,True))
        top.addSpacing(10);top.addWidget(text('水溶解度预测',16,MUTED))
        top.addStretch()
        top.addWidget(text('本地离线  ·  v1.2',13,TEAL,True))
        self.report=button('续训对照报告',self.show_report)
        top.addWidget(self.report)
        layout.addLayout(top)
        body=box(True,16)
        layout.addLayout(body,1)
        left,form=card(gap=9,pad=18)
        left.setMinimumWidth(345)
        body.addWidget(left,4)
        form.addWidget(text('输入分子',20,INK,True))
        form.addWidget(text('SMILES  ·  单个净电荷为零的有机分子',13,MUTED))
        self.input=QLineEdit()
        self.input.setPlaceholderText('输入或粘贴 SMILES')
        self.input.setAccessibleName('分子 SMILES')
        self.input.setMaxLength(4096)
        self.input.setClearButtonEnabled(True)
        self.input.returnPressed.connect(self.estimate)
        self.input.setText(EXAMPLES['香豆素'])
        form.addWidget(self.input)
        chips=box(True,5);self.samples=[]
        for key,s in EXAMPLES.items():
            btn=button(key,lambda checked=False,v=s:self.fill_sample(v),'chip')
            self.samples.append(btn);chips.addWidget(btn)
        chips.addStretch()
        form.addLayout(chips)
        self.molecule=QLabel();self.molecule.setMinimumHeight(136)
        self.molecule.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Expanding)
        self.molecule.setAlignment(Qt.AlignCenter)
        form.addWidget(self.molecule,1)
        self.identity=text('',13,MUTED)
        self.identity.setAlignment(Qt.AlignCenter)
        form.addWidget(self.identity)
        form.addWidget(rule())
        form.addWidget(text('计算模式',14,INK,True))
        self.mode=QComboBox()
        self.mode.setAccessibleName('计算模式')
        self.mode.addItem('精细   ·   1.2 续训权重','precision')
        self.mode.addItem('对照   ·   1.1 上一版精细权重','previous')
        self.mode.addItem('快速   ·   1.0 二维分子图','fast')
        self.mode.addItem('对照   ·   1.0 续训前权重','original')
        self.mode.insertItem(1,'轻量   ·   1.2 三维，不运行上下文回归','compact')
        form.addWidget(self.mode)
        dev_row=box(True,8)
        dev_row.addWidget(text('计算设备',13,MUTED))
        self.device_box=QComboBox()
        self.device_box.setAccessibleName('计算设备')
        for label,value in available_device_options():
            self.device_box.addItem(label,value)
        dev_row.addWidget(self.device_box,1)
        form.addLayout(dev_row)
        self.run_button=button('预测水溶解度',self.estimate,'primary')
        form.addWidget(self.run_button)
        opts=box(True,8)
        self.batch_button=button('批量导入 CSV',self.batch)
        self.save_button=button('导出本条结果',self.save)
        opts.addWidget(self.batch_button);opts.addWidget(self.save_button)
        form.addLayout(opts)
        form.addWidget(text('批量文件需含 SMILES 列，可选 id 列。\n1.2 使用 15,724 个拟合结构。',12,MUTED,wrap=True))
        rhs=box(gap=11)
        body.addLayout(rhs,6)
        banner,hero=card('banner',6,18)
        self.banner=banner
        rhs.addWidget(banner)
        header=box(True)
        header.addWidget(text('预测值   /   log₁₀[S / (mol·L⁻¹)]',14,'#d3ede9',True))
        header.addStretch()
        self.which=text('',13,'#93e6d8',True)
        header.addWidget(self.which);hero.addLayout(header)
        value=box(True,14)
        self.number=text('',46,'white',True)
        self.number.setTextInteractionFlags(Qt.TextSelectableByMouse)
        value.addWidget(self.number);value.addStretch()
        equivalents=box(gap=2)
        self.molar=text('',16,'white',True)
        self.mass=text('',14,'#d3ede9')
        equivalents.addWidget(self.molar);equivalents.addWidget(self.mass)
        value.addLayout(equivalents)
        hero.addLayout(value)
        self.interval=Interval()
        hero.addWidget(self.interval)
        self.bounds=text('',14,'#f5fffd',True)
        hero.addWidget(self.bounds)
        info,panel=card(gap=6,pad=14)
        rhs.addWidget(info)
        self.flags=text('',14,TEAL,True,True)
        panel.addWidget(self.flags)
        self.caveat=text('',13,MUTED,False,True)
        self.caveat.setMinimumHeight(34)
        panel.addWidget(self.caveat)
        bottom,near=card(gap=6,pad=14)
        rhs.addWidget(bottom,1)
        line=box(True,12)
        line.addWidget(text('相似的训练分子',16,INK,True))
        line.addStretch()
        line.addWidget(text('相似度',12,MUTED))
        line.addSpacing(4)
        line.addWidget(text('实测 logS',12,MUTED))
        near.addLayout(line)
        self.neighbors=[]
        for _ in range(3):
            near.addWidget(rule())
            nb=Neighbor();self.neighbors.append(nb)
            near.addWidget(nb,1)
        near.addWidget(text('相似度按 Morgan 指纹计算。指纹相同的分子也可能有不同结构。',12,MUTED,wrap=True))
        self.status=text('就绪',13,TEAL,True,True)
        layout.addWidget(self.status)
        layout.addWidget(text('仅用于近室温水溶解度初筛。模型未指定精确 pH、温度或晶型。'+NOTE,12,MUTED,False,True))
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.job=None;self.model=None;self._loaded_device=None;self.sample=None;self.error_msg=''
        self.timer=QTimer(self);self.timer.setInterval(150); self.timer.timeout.connect(self.finish)
        self.structure_timer=QTimer(self);self.structure_timer.setSingleShot(True)
        self.structure_timer.timeout.connect(self.redraw)
        self.input.textChanged.connect(self.invalidate)
        self.mode.currentIndexChanged.connect(self.invalidate)
        self.device_box.currentIndexChanged.connect(self.invalidate)
        self._build_menus()
        self.redraw()
        self.display(load(ROOT/'results/example-1.2.json'),True)
        self.status.setText('正在显示已保存的香豆素示例。输入结构后按回车即可预测。')

    def _build_menus(self):
        bar=self.menuBar()
        file_menu=bar.addMenu('文件')
        act_open=QAction('批量导入 CSV…',self)
        act_open.setShortcut(QKeySequence.Open)
        act_open.triggered.connect(self.batch)
        file_menu.addAction(act_open)
        act_save=QAction('导出本条结果…',self)
        act_save.setShortcut(QKeySequence.Save)
        act_save.triggered.connect(self.save)
        file_menu.addAction(act_save)
        file_menu.addSeparator()
        act_report=QAction('续训对照报告',self)
        act_report.setShortcut(QKeySequence('Ctrl+R'))
        act_report.triggered.connect(self.show_report)
        file_menu.addAction(act_report)

        pred_menu=bar.addMenu('预测')
        act_run=QAction('预测水溶解度',self)
        act_run.setShortcut(QKeySequence('Ctrl+Return'))
        act_run.triggered.connect(self.estimate)
        pred_menu.addAction(act_run)
        pred_menu.addSeparator()
        for idx in range(self.mode.count()):
            label=self.mode.itemText(idx)
            act=QAction(label,self)
            act.setShortcut(QKeySequence(f'Ctrl+{idx+1}'))
            act.triggered.connect(lambda checked=False,i=idx:self.mode.setCurrentIndex(i))
            pred_menu.addAction(act)

        help_menu=bar.addMenu('帮助')
        act_about=QAction('关于 MolAstria Chemical AI',self)
        act_about.setMenuRole(QAction.AboutRole)
        act_about.triggered.connect(self.show_about)
        help_menu.addAction(act_about)
        act_docs=QAction('查看本地说明',self)
        act_docs.triggered.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(ROOT/('README.zh-CN.md' if (ROOT/'README.zh-CN.md').exists() else 'README.md')))))
        help_menu.addAction(act_docs)

    def show_about(self):
        from . import __version__
        QMessageBox.about(self,'关于 MolAstria Chemical AI',
            f'MolAstria Chemical AI v{__version__}\n\n'
            '近室温水溶解度本地离线预测（精细或轻量模式、校准预测区间与近邻参照）。\n\n'
            f'运行环境：{platform_summary()}\n'
            f'模型目录：{MODEL_DIR}\n\n'
            '提示：Apple Silicon 上自动模式默认使用 CPU 以避免 TabICLv2 的 MPS 减速与 AMP 数值漂移；'
            '选择「MPS (Metal 混合)」时图编码器与融合网络将运行在 Metal 上。')

    def show_report(self):
        p=ROOT/'results/report.html'
        if not p.exists():p=ROOT/'README.md'
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def fill_sample(self,s):
        self.input.setText(s)
        self.estimate()

    def redraw(self):
        from rdkit import Chem,rdBase
        from rdkit.Chem import rdMolDescriptors as rm,Descriptors
        s=self.input.text().strip()
        try:
            pm=draw(s,min(325,max(260,self.molecule.width()-15)),158,self.devicePixelRatioF())
            self.molecule.setPixmap(pm)
            with rdBase.BlockLogs():m=Chem.MolFromSmiles(s) if s and not pm.isNull() else None
            self.identity.setText(f'{rm.CalcMolFormula(m)}    ·    {Descriptors.MolWt(m):.2f} g/mol' if m else '请核对分子结构')
        except Exception:
            self.molecule.clear(); self.identity.setText('请核对分子结构')

    def invalidate(self,*_):
        self.sample=None
        self.structure_timer.start(175)
        self.number.setText('—');self.which.setText('等待预测')
        self.bounds.setText('目标 90% 预测区间');self.molar.clear();self.mass.clear()
        self.interval.values=None;self.interval.update()
        self.flags.setText('适用范围');self.caveat.setText('请使用单一有机分子，支持 3 至 70 个重原子。不支持盐和混合物。')
        for nb in self.neighbors:
            nb.s='';nb.smiles.clear();nb.origin.clear();nb.pic.clear();nb.sim.clear();nb.measurement.clear()
        self.save_button.setEnabled(False)
        self.status.setText('输入有变更，请重新预测。')

    def display(self,r,example=False):
        if 'error' in r:
            self.invalidate()
            self.which.setText('未预测')
            self.flags.setText('请检查输入')
            self.caveat.setText(r['message'])
            self.status.setText('未预测   ·   '+r['message']); self.error_msg=r['message']
            return
        self.sample=r
        self.number.setText(f"{r['logS']:.2f}")
        self.molar.setText(f"{r['mol_L']:.3g} mol/L")
        mg=r['mg_L']
        self.mass.setText((f"{float(f'{mg:.3g}'):,.0f}" if 1000<=mg<1e7 else f"{mg:.3g}")+' mg/L')
        tag=('精细 1.2' if r.get('model_version')=='1.2' else '对照 '+r['model_version']) if r['mode']=='precision' else '快速 1.0'
        if r['mode']=='compact':tag='轻量 1.2'
        dev_tag='MPS 混合' if (r['device']=='mps' and r['mode']=='precision') else r['device'].upper()
        self.which.setText('示例  ·  '+tag if example else tag+'  ·  '+dev_tag)
        self.bounds.setText(f"目标 90% 预测区间      {r['lower90']:.2f}  至  {r['upper90']:.2f}    logS")
        self.interval.values=(r['lower90'],r['logS'],r['upper90']);self.interval.update()
        same='训练集有相同连接结构' if r['in_training'] else '训练集无相同连接结构'
        scaf='无环分子' if r['scaffold']=='<acyclic>' else ('已见骨架' if r['known_scaffold'] else '新骨架')
        comparison=f"   ·   1.1 预测 {r['parent_logS']:.2f}" if 'parent_logS' in r else ''
        self.flags.setText(same+'   ·   '+scaf+comparison)
        self.caveat.setText(' '.join(r['warnings']) or '结构在模型支持范围内。请结合下方近邻和预测区间判断，实验条件不同可能导致偏差。')
        for item,n in zip(self.neighbors,r['neighbors']):item.fill(n)
        self.save_button.setEnabled(True)

    def path_for(self,name):
        path,_=QFileDialog.getSaveFileName(self,'另存为新文件',str(default_save_dir()/name),'CSV (*.csv)')
        if not path:return
        if Path(path).exists():
            self.status.setText('该文件已存在，请另选名称。')
            return
        return path

    def save(self):
        if not self.sample:return
        target=self.path_for('MolAstria-logS.csv')
        if target:
            try:
                write_csv(target,[1],[self.sample]);self.status.setText('已导出至 '+target)
            except OSError as e:self.status.setText(str(e))

    def set_busy(self,busy):
        for w in [self.run_button,self.batch_button,self.input,self.mode,self.device_box,*self.samples]:
            w.setEnabled(not busy)
        self.save_button.setEnabled(not busy and self.sample is not None)
        self.run_button.setText('计算中…' if busy else '预测水溶解度')

    def process(self,pairs,mode,device_req,path):
        from .predict import Predictor
        version={'precision':'1.2','compact':'1.2','previous':'1.1','original':'1.0','fast':'1.0'}[mode]
        if self.model is None or self.model.version!=version or self._loaded_device!=device_req:
            self.model=None
            import gc
            gc.collect()
            empty_accelerator_cache()
            self.model=Predictor(device=device_req,continuation=version)
            self._loaded_device=device_req
        ids,smiles=zip(*pairs)
        results=self.model.predict_many(smiles,mode if mode in ('fast','compact') else 'precision')
        if path:
            write_csv(path,ids,results)
            return f'批量完成   ·   {len(results)} 条中 {sum("error" in r for r in results)} 条未预测。已保存至 {path}'
        return results[0]

    def submit(self,pairs,path=None):
        if self.job:return
        self.error_msg=''
        self.set_busy(True)
        self.status.setText(f'正在本地处理 {len(pairs)} 个结构。精细模式在 CPU 上可能需要数分钟。')
        self.job=self.pool.submit(self.process,pairs,self.mode.currentData(),self.device_box.currentData(),path)
        self.timer.start()

    def estimate(self):
        smi=self.input.text().strip()
        if not smi:self.status.setText('请先输入 SMILES。');return
        self.submit([(1,smi)])

    def batch(self):
        src,_=QFileDialog.getOpenFileName(self,'读取 SMILES 表',str(ROOT),'CSV (*.csv)')
        if not src:return
        try:pairs=read_csv(src)
        except Exception as e:self.status.setText('无法读取文件。'+str(e));return
        target=self.path_for(Path(src).stem+'-MolAstria.csv')
        if target:self.submit(pairs,target)

    def finish(self):
        if self.job is None or not self.job.done():return
        self.timer.stop()
        try:
            result=self.job.result()
            if isinstance(result,str):self.status.setText(result)
            else:
                self.status.setText('预测完成，结果可导出为 CSV。')
                self.display(result)
        except Exception as e:
            self.error_msg=str(e)
            self.status.setText('未完成。可尝试快速模式或检查本地环境。'+str(e)[:145])
        finally:
            self.job=None;self.set_busy(False)

    def closeEvent(self,e):
        if self.job is not None:
            self.status.setText('正在计算，完成后即可关闭。');e.ignore()
        else:
            self.pool.shutdown(wait=False);e.accept()

def main():
    app=QApplication(sys.argv)
    app.setApplicationName('MolAstria Chemical AI')
    app.setApplicationDisplayName('MolAstria Chemical AI')
    app.setOrganizationName('MolAstria')
    app.setOrganizationDomain('molastria.ai')
    if is_macos():
        app.setQuitOnLastWindowClosed(True)
        hints=app.styleHints()
        if hasattr(hints,'setColorScheme') and hasattr(Qt,'ColorScheme'):
            hints.setColorScheme(Qt.ColorScheme.Light)
    app.setWindowIcon(QIcon(brand(128,2)))
    if not (MODEL_DIR/'v12/model.json').is_file() or not (ROOT/'results/example-1.2.json').is_file():
        QMessageBox.warning(None,'MolAstria','请先在项目目录运行 python download_model.py')
        return 1
    window=Window()
    window.show()
    return app.exec()
if __name__=='__main__':sys.exit(main())
