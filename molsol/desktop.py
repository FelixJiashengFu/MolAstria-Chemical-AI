"""Local Qt application. No web service or network connection is required."""
import sys, csv, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PySide6.QtCore import Qt,QTimer,QSize,QUrl,QRectF,QPointF
from PySide6.QtGui import (QAction,QColor,QFont,QFontDatabase,QKeySequence,QPainter,QPen,QPixmap,QDesktopServices,
                           QIcon,QPolygonF,QFontMetrics)
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QLabel,QVBoxLayout,QHBoxLayout,
    QPushButton,QLineEdit,QComboBox,QFileDialog,QInputDialog,QFrame,QMessageBox,QScrollArea,QSizePolicy,QButtonGroup)
from .common import ROOT,ART,MODEL_DIR,load
from .cli import read_csv,write_csv
from .endpoint_catalog import ENDPOINTS,ENDPOINTS14,SHORT,TIPS
from .scenario import screening_target
from .platform_utils import (available_device_options, default_save_dir, empty_accelerator_cache,
                             is_macos, is_windows, platform_summary, ui_font_families)

INK='#142f36'
TEAL='#00685e'
MUTED='#4b6469'
PAPER='#f2f5f4'
EXAMPLES={'香豆素':'O=c1ccc2ccccc2o1','咖啡因':'Cn1c(=O)c2c(ncn2C)n(C)c1=O',
          '环辛烷':'C1CCCCCCC1','香草醛':'COc1cc(C=O)ccc1O'}
NOTE='目标覆盖率为 90%，各类实验的实际覆盖率不同。极难溶结构须实测复核。'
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
QPushButton#endpoint {{font-size:13px;padding:6px 3px;min-height:41px;background:#ffffff;border:1px solid #cadbd7;}}
QPushButton#endpoint:hover {{background:#e2f1ef;}}
QPushButton#endpoint:checked {{background:#d1eee8;color:#004c43;border:2px solid #167567;padding:5px 2px;}}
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
        ref=f"测量 ID {d['line']}" if 'activity_ids' in d else (f"第 {d['line']} 行" if isinstance(d['line'],int) else str(d['line']))
        origin=d.get('source','AqSolDBc')
        if origin=='SolCbio3':ref='记录 '+ref.removeprefix('SolCbio3-')
        self.origin.setText(f"{origin}  ·  {ref}"+('  ·  需复核' if d.get('unit_review') else ''))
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
        self.resize(1120,838)
        self.setMinimumSize(880,625)
        area=QScrollArea()
        area.setWidgetResizable(True)
        self.setCentralWidget(area)
        page=QWidget()
        page.setObjectName('page')
        area.setWidget(page)
        layout=box(gap=7,margins=(24,9,24,8));page.setLayout(layout)
        top=box(True,12)
        icon=QLabel();icon.setPixmap(brand(40,2))
        top.addWidget(icon);top.addWidget(text('MolAstria',24,INK,True))
        top.addWidget(text('Chemical AI',16,TEAL,True))
        top.addSpacing(10);top.addWidget(text('水溶解度预测',16,MUTED))
        top.addStretch()
        top.addWidget(text('本地离线  ·  v1.4',13,TEAL,True))
        self.calibrator=None
        self.calibration_button=button('本地校准',self.calibration_dialog)
        self.calibration_button.setToolTip('用同一实验条件下的实测表，为当前测量类型单独校准。')
        top.addWidget(self.calibration_button)
        self.report=button('模型验证报告',self.show_report)
        top.addWidget(self.report)
        layout.addLayout(top)
        body=box(True,16)
        layout.addLayout(body,1)
        left,form=card(gap=6,pad=16)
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
        self.input.setText(EXAMPLES['咖啡因'])
        form.addWidget(self.input)
        chips=box(True,5);self.samples=[]
        for key,s in EXAMPLES.items():
            btn=button(key,lambda checked=False,v=s:self.fill_sample(v),'chip')
            self.samples.append(btn);chips.addWidget(btn)
        chips.addStretch()
        form.addLayout(chips)
        self.molecule=QLabel();self.molecule.setMinimumHeight(112)
        self.molecule.setSizePolicy(QSizePolicy.Ignored,QSizePolicy.Ignored)
        self.molecule.setAlignment(Qt.AlignCenter)
        form.addWidget(self.molecule,1)
        self.identity=text('',13,MUTED)
        self.identity.setAlignment(Qt.AlignCenter)
        form.addWidget(self.identity)
        form.addWidget(rule())
        form.addWidget(text('计算模式',14,INK,True))
        self.mode=QComboBox()
        self.mode.setAccessibleName('计算模式')
        self.mode.addItem('1.4   ·   多终点分子图','graph')
        self.mode.addItem('1.3   ·   分子图对照','graph13')
        if (MODEL_DIR/'v12/model.json').is_file():
            self.mode.addItem('1.2   ·   轻量三维','compact')
            self.mode.addItem('1.2   ·   精细三维','precision')
            self.mode.addItem('1.1   ·   精细对照','previous')
            self.mode.addItem('1.0   ·   快速二维','fast')
            self.mode.addItem('1.0   ·   原版精细','original')
        form.addWidget(self.mode)
        dev_row=box(True,8)
        dev_row.addWidget(text('计算设备',13,MUTED))
        self.device_box=QComboBox()
        self.device_box.setAccessibleName('计算设备')
        for label,value in available_device_options():
            self.device_box.addItem(label,value)
        dev_row.addWidget(self.device_box,1)
        form.addLayout(dev_row)
        threshold=box(True,8)
        threshold.addWidget(text('目标浓度',13,MUTED))
        self.target=QLineEdit()
        self.target.setPlaceholderText('选填，单位 mg/L')
        self.target.setAccessibleName('目标浓度，单位毫克每升')
        self.target.setClearButtonEnabled(True)
        threshold.addWidget(self.target,1)
        form.addLayout(threshold)
        extensions=box(True,8)
        self.ph_button=button('pKa 与 pH 曲线',self.open_ph)
        self.lab_button=button('熔点与 logP',self.open_lab)
        self.ph_button.setEnabled(False)
        self.lab_button.setEnabled(False)
        extensions.addWidget(self.ph_button);extensions.addWidget(self.lab_button)
        form.addLayout(extensions)
        experiments=box(True,8)
        self.screen_data=None
        self.screen_button=button('pH 7.4 筛选',self.open_screen)
        self.temp_button=button('温度曲线',self.open_temperature)
        self.screen_button.setToolTip('查看 1、10 和 30 mg/L 的达标概率。仅适用于含氮分子。')
        self.temp_button.setToolTip('在 10–60 °C 之间估算纯水中 logS 的变化，可输入一或两个实测点。')
        experiments.addWidget(self.screen_button)
        experiments.addWidget(self.temp_button)
        form.addLayout(experiments)
        self.run_button=button('预测水溶解度',self.estimate,'primary')
        form.addWidget(self.run_button)
        opts=box(True,8)
        self.batch_button=button('批量导入 CSV',self.batch)
        self.save_button=button('导出本条结果',self.save)
        opts.addWidget(self.batch_button);opts.addWidget(self.save_button)
        form.addLayout(opts)
        self.tip=text('批量 CSV 需含 SMILES 列，可选 id 列。\n1.4 批量支持六项 logS、筛选或温度曲线。',12,MUTED,wrap=True)
        form.addWidget(self.tip)
        rhs=box(gap=11)
        body.addLayout(rhs,6)
        self.strip=QWidget()
        tabs=box(True,gap=6)
        self.strip.setLayout(tabs)
        self.selected='auto'
        self.profile_data=None
        self.tabgroup=QButtonGroup(self)
        self.tabs={}
        for ep in ENDPOINTS14:
            w=button(SHORT[ep]+'\n—',lambda checked=False,key=ep:self.select_endpoint(key),'endpoint')
            w.setToolTip(TIPS[ep]);w.setAccessibleName(SHORT[ep])
            w.setCheckable(True);w.setChecked(ep==self.selected)
            self.tabgroup.addButton(w);self.tabs[ep]=w
            tabs.addWidget(w,1)
        rhs.addWidget(self.strip)
        banner,hero=card('banner',6,18)
        self.banner=banner
        rhs.addWidget(banner)
        header=box(True)
        self.headline=text('预测值   /   log₁₀[S / (mol·L⁻¹)]',14,'#d3ede9',True)
        header.addWidget(self.headline)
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
        self.target_label=text('',13,'#ffda93',True,True)
        self.target_label.hide()
        hero.addWidget(self.target_label)
        self.local_estimate=text('',13,'#aaf1e6',True,True)
        self.local_estimate.hide()
        hero.addWidget(self.local_estimate)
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
        self.near_label=text('相似的训练分子',16,INK,True)
        line.addWidget(self.near_label)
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
        layout.addWidget(text('常规终点用于近室温水溶解度初筛，未指定精确的 pH、温度或晶型。'+NOTE,12,MUTED,False,True))
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.job=None;self.model=None;self._loaded_device=None;self.sample=None;self.error_msg=''
        self.timer=QTimer(self);self.timer.setInterval(150); self.timer.timeout.connect(self.finish)
        self.structure_timer=QTimer(self);self.structure_timer.setSingleShot(True)
        self.structure_timer.timeout.connect(self.redraw)
        self.input.textChanged.connect(self.invalidate)
        self.mode.currentIndexChanged.connect(self.invalidate)
        self.device_box.currentIndexChanged.connect(self.invalidate)
        self.target.textChanged.connect(self.update_target)
        self._build_menus()
        self.redraw()
        self.show_profile(load(ROOT/'results/example-1.4.json'),True)
        self.status.setText('正在显示已保存的咖啡因示例。输入结构后按回车即可预测。')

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
        act_report=QAction('模型验证报告',self)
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
        help_menu.addSeparator()
        star=QAction('☆ 在 GitHub 上点星',self)
        star.triggered.connect(lambda:QDesktopServices.openUrl(QUrl('https://github.com/FelixJiashengFu/MolAstria-Chemical-AI')))
        help_menu.addAction(star)

    def show_about(self):
        from . import __version__
        QMessageBox.about(self,'关于 MolAstria Chemical AI',
            f'MolAstria Chemical AI v{__version__}\n\n'
            '本地离线多终点水溶解度预测、校准区间与同类近邻。\n\n'
            f'运行环境：{platform_summary()}\n'
            f'模型目录：{MODEL_DIR}\n\n'
            '提示：Apple Silicon 上自动模式默认使用 CPU 以避免 TabICLv2 的 MPS 减速与 AMP 数值漂移；'
            '选择「MPS (Metal 混合)」时图编码器与融合网络将运行在 Metal 上。')

    def show_report(self):
        p=ROOT/'results/report-1.4.html'
        if not p.exists():p=ROOT/'README.md'
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def fill_sample(self,s):
        self.input.setText(s)
        self.estimate()

    def select_endpoint(self,key):
        self.selected=key
        self.tabs[key].setChecked(True)
        if self.profile_data:
            self.display(self.profile_data[key],self.example)
            self.status.setText(('咖啡因示例   ·   ' if self.example else '')+TIPS[key])
        else:
            self.headline.setText(SHORT[key]+'   /   log₁₀[S / (mol·L⁻¹)]')
            self.status.setText(TIPS[key])

    def show_profile(self,profile,example=False):
        if 'error' in profile[self.selected]:
            self.display(profile[self.selected])
            return
        self.screen_data=profile.get('screen74')
        self.profile_data={k:v for k,v in profile.items() if k!='screen74'}
        self.example=example
        for ep,r in self.profile_data.items():
            self.tabs[ep].setText(SHORT[ep]+f"\n{r['logS']:.2f}")
        self.display(profile[self.selected],example)
        for w in (self.ph_button,self.lab_button):w.setEnabled(self.job is None)
        self.screen_button.setEnabled(self.job is None and self.screen_data is not None)
        self.temp_button.setEnabled(self.job is None and self.mode.currentData()=='graph')

    def open_screen(self):
        if self.screen_data and self.job is None:
            from .experiment_dialog import ScreenDialog
            ScreenDialog(self.screen_data,self).exec()

    def open_temperature(self):
        if self.profile_data and self.mode.currentData()=='graph' and self.job is None:
            from .experiment_dialog import TemperatureDialog
            TemperatureDialog(self.profile_data['water'],self).exec()

    def open_lab(self):
        if self.profile_data and self.job is None:
            from .lab_dialog import LabDialog
            LabDialog(self.profile_data['intrinsic'],self).exec()

    def calibration_dialog(self):
        if self.job or self.mode.currentData()!='graph':return
        if self.calibrator is not None:
            lab=SHORT[self.calibrator.endpoint]
            if QMessageBox.question(self,'清除本地校准',f'清除当前会话中的{lab}校准并恢复原结果？实测文件保持不变。')==QMessageBox.Yes:
                self.calibrator=None
                self.calibration_button.setText('本地校准')
                if self.profile_data:self.display(self.profile_data[self.selected],self.example)
                self.status.setText('已清除本地校准，原权重和文件均未修改。')
            return
        info=(f'当前测量类型为「{SHORT[self.selected]}」。请仅使用此类型、同一实验条件下的独立实测值。\n\n'
              'CSV 需含 SMILES 和 observed_logS，单位为 log₁₀(mol/L)。至少 12 个不同的分子，建议 45 个以上。'
              '不允许重复结构或使用模型的拟合、开发和校准记录。请勿把预测值填为实测值。\n\n'
              '原值会保留，校正结果仅适用于当前实验条件。数据在本机处理，关闭后清除校准参数。')
        msg=QMessageBox(self);msg.setWindowTitle('导入实测溶解度')
        msg.setText(info)
        choose=msg.addButton('选择实测 CSV',QMessageBox.AcceptRole)
        msg.addButton('取消',QMessageBox.RejectRole)
        msg.exec()
        if msg.clickedButton()!=choose:return
        path,_=QFileDialog.getOpenFileName(self,'选择同一测量类型的实测表',str(ROOT),'CSV (*.csv)')
        if path:self.start_calibration(path)

    def start_calibration(self,path):
        if self.job or self.mode.currentData()!='graph':return
        self.set_busy(True);self.error_msg=''
        self.status.setText('正在核对实测表中的结构并估计偏差和区间。')
        self.job=self.pool.submit(self.fit_local,path,self.device_box.currentData(),self.selected)
        self.timer.start()

    def fit_local(self,path,device_req,ep):
        from .local_calibration import LocalCalibration
        self.ensure_model('graph',device_req)
        return ('calibration',LocalCalibration.from_csv(path,self.model,ep))

    def open_ph(self):
        if self.profile_data and self.job is None:
            from .ph_dialog import ScenarioDialog
            ScenarioDialog(self.profile_data['intrinsic'],self).exec()

    def update_target(self,*_):
        raw=self.target.text().strip()
        self.target_label.setVisible(bool(raw))
        self.save_button.setEnabled(self.sample is not None and self.job is None)
        if not raw:return
        try:
            value=float(raw)
            if not 0<value<float('inf'):raise ValueError
            if not self.sample:
                self.target_label.setText(f'目标 {value:.4g} mg/L   ·   等待预测')
                return
            result=screening_target(self.sample,value)
            state={'above':'区间整体高于目标','below':'区间整体低于目标','overlaps':'区间包含目标，需实测确认'}
            self.target_label.setText(f"目标 {value:.4g} mg/L   ·   "+state[result['interval_vs_target']])
            if self.sample.get('local_status')=='applied':
                adj=screening_target(dict(self.sample,lower90=self.sample['local_lower90'],upper90=self.sample['local_upper90']),value)
                if result['interval_vs_target']==adj['interval_vs_target']:
                    both={'above':'均高于目标','below':'均低于目标','overlaps':'均包含目标，需实测确认'}
                    self.target_label.setText(f"目标 {value:.4g} mg/L   ·   原区间与校正区间{both[adj['interval_vs_target']]}")
                else:self.target_label.setText(f"目标 {value:.4g} mg/L   ·   原值{state[result['interval_vs_target']]}，本地{state[adj['interval_vs_target']]}")
        except ValueError:
            self.target_label.setText('目标浓度需要填写大于零的有限数。')
            self.save_button.setEnabled(False)

    def redraw(self):
        from rdkit import Chem,rdBase
        from rdkit.Chem import rdMolDescriptors as rm,Descriptors
        s=self.input.text().strip()
        try:
            pm=draw(s,min(325,max(260,self.molecule.width()-15)),min(168,max(108,self.molecule.height()-4)),self.devicePixelRatioF())
            self.molecule.setPixmap(pm)
            with rdBase.BlockLogs():m=Chem.MolFromSmiles(s) if s and not pm.isNull() else None
            self.identity.setText(f'{rm.CalcMolFormula(m)}    ·    {Descriptors.MolWt(m):.2f} g/mol' if m else '请核对分子结构')
        except Exception:
            self.molecule.clear(); self.identity.setText('请核对分子结构')

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'structure_timer'):self.structure_timer.start(75)

    def invalidate(self,*_):
        self.sample=None
        self.profile_data=None
        self.ph_button.setEnabled(False)
        self.lab_button.setEnabled(False)
        self.screen_data=None
        self.screen_button.setEnabled(False)
        self.temp_button.setEnabled(False)
        latest=self.mode.currentData()=='graph'
        graph=self.mode.currentData() in ('graph','graph13')
        self.tabs['literature'].setVisible(latest)
        if not latest and self.selected=='literature':
            self.selected='auto'
            self.tabs['auto'].setChecked(True)
        self.screen_button.setVisible(latest)
        self.temp_button.setVisible(latest)
        self.calibration_button.setVisible(latest)
        self.local_estimate.hide()
        self.strip.setVisible(graph)
        self.ph_button.setVisible(graph)
        self.lab_button.setVisible(graph)
        self.tip.setText('批量 CSV 需含 SMILES 列，可选 id 列。\n'+('1.4 批量支持六项 logS、筛选或温度曲线。' if latest else ('1.3 批量导出五项 logS。' if graph else '当前模式仅返回一项水相预测。')))
        for ep,w in self.tabs.items():w.setText(SHORT[ep]+'\n—')
        self.headline.setText((SHORT[self.selected] if graph else '预测值')+'   /   log₁₀[S / (mol·L⁻¹)]')
        self.near_label.setText('相似的训练分子')
        self.update_target()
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
        self.local_estimate.hide()
        if self.calibrator is not None and r.get('model_version')=='1.4' and r.get('endpoint')==self.calibrator.endpoint and not example:
            r=self.calibrator.apply(r)
            if r['local_status']=='applied':
                self.local_estimate.setText(f"本地校正 {r['local_logS']:.2f}   ·   区间 {r['local_lower90']:.2f} 至 {r['local_upper90']:.2f}   ·   区间校准 {r['local_n_interval']} 例")
            else:self.local_estimate.setText('与实测表重合，保留原预测。')
            self.local_estimate.show()
        self.sample=r
        self.number.setText(f"{r['logS']:.2f}")
        self.molar.setText(f"{r['mol_L']:.3g} mol/L")
        mg=r['mg_L']
        self.mass.setText((f"{float(f'{mg:.3g}'):,.0f}" if 1000<=mg<1e7 else f"{mg:.3g}")+' mg/L')
        tag=('精细 1.2' if r.get('model_version')=='1.2' else '对照 '+r['model_version']) if r['mode']=='precision' else '快速 1.0'
        if r['mode']=='compact':tag='轻量 1.2'
        if r['mode']=='graph':tag='分子图 '+r['model_version']
        self.headline.setText(r.get('endpoint_label','预测值')+'   /   log₁₀[S / (mol·L⁻¹)]')
        self.near_label.setText(('同类实验近邻' if r['mode']=='graph' else '相似的训练分子'))
        dev_tag='MPS 混合' if (r['device']=='mps' and r['mode']=='precision') else r['device'].upper()
        self.which.setText('示例  ·  '+tag if example else tag+'  ·  '+dev_tag)
        self.bounds.setText(f"目标 90% 预测区间      {r['lower90']:.2f}  至  {r['upper90']:.2f}    logS")
        self.interval.values=(r['lower90'],r['logS'],r['upper90']);self.interval.update()
        same='训练集有相同连接结构' if r['in_training'] else '训练集无相同连接结构'
        scaf='无环分子' if r['scaffold']=='<acyclic>' else ('已见骨架' if r['known_scaffold'] else '新骨架')
        comparison=f"   ·   1.1 预测 {r['parent_logS']:.2f}" if 'parent_logS' in r else ''
        if r['mode']=='graph':
            if r['in_training']:same='同类实验有相同结构' if r['in_endpoint_fit'] else '其他训练记录有相同结构'
            comparison=f"   ·   区间校准 {r['calibration_n']} 例"
        if r.get('intrinsic_method')=='support_blend':
            comparison=f"   ·   专用模型 {r['intrinsic_direct_logS']:.2f}   ·   水相校正权重 {1.-r['intrinsic_support']:.0%}"
        self.flags.setText(same+'   ·   '+scaf+comparison)
        self.caveat.setText(' '.join(r['warnings']) or '结构在模型支持范围内。请结合下方近邻和预测区间判断，实验条件不同可能导致偏差。')
        if r.get('intrinsic_method')=='support_blend':
            self.flags.setToolTip(f"专用模型 {r['intrinsic_direct_logS']:.3f}，水相校正估计 {r['intrinsic_transfer_logS']:.3f}。权重表示结构相似程度，不是预测正确率。")
        else:self.flags.setToolTip('')
        for item,n in zip(self.neighbors,r['neighbors']):item.fill(n)
        self.update_target()

    def path_for(self,name):
        path,_=QFileDialog.getSaveFileName(self,'另存为新文件',str(default_save_dir()/name),'CSV (*.csv)')
        if not path:return
        if Path(path).exists():
            self.status.setText('该文件已存在，请另选名称。')
            return
        return path

    def save(self):
        if not self.sample:return
        row=self.sample.copy()
        raw=self.target.text().strip()
        if raw:
            try:
                row.update(screening_target(row,raw))
                if row.get('local_status')=='applied':
                    row['local_interval_vs_target']=screening_target(dict(row,lower90=row['local_lower90'],upper90=row['local_upper90']),raw)['interval_vs_target']
            except ValueError:self.update_target();return
        target=self.path_for('MolAstria-logS.csv')
        if target:
            try:
                write_csv(target,[1],[row]);self.status.setText('已导出至 '+target)
            except OSError as e:self.status.setText(str(e))

    def set_busy(self,busy):
        for w in [self.run_button,self.batch_button,self.input,self.mode,self.device_box,self.target,self.strip,self.calibration_button,*self.samples]:
            w.setEnabled(not busy)
        for w in (self.ph_button,self.lab_button):w.setEnabled(not busy and self.profile_data is not None)
        self.screen_button.setEnabled(not busy and self.screen_data is not None)
        self.temp_button.setEnabled(not busy and self.profile_data is not None and self.mode.currentData()=='graph')
        self.update_target()
        if busy:self.save_button.setEnabled(False)
        self.run_button.setText('计算中…' if busy else '预测水溶解度')

    def ensure_model(self,mode,device_req):
        from .predict import Predictor
        version={'graph':'1.4','graph13':'1.3','precision':'1.2','compact':'1.2','previous':'1.1','original':'1.0','fast':'1.0'}[mode]
        if self.model is None or self.model.version!=version or self._loaded_device!=device_req:
            self.model=None
            import gc
            gc.collect()
            empty_accelerator_cache()
            self.model=Predictor(device=device_req,continuation=version)
            self._loaded_device=device_req

    def process(self,pairs,mode,device_req,path,target='',experiment=''):
        self.ensure_model(mode,device_req)
        ids,smiles=zip(*pairs)
        if path and experiment=='screen74':
            results=self.model.predict_many(smiles,endpoint='screen74')
        elif path and experiment=='temperature':
            results=self.model.temperature_many(smiles,range(10,61,5))
        elif mode in ('graph','graph13'):
            ends=ENDPOINTS14+('screen74',) if not path and mode=='graph' else None
            profiles=self.model.predict_profiles(smiles,ends)
            if not path:return profiles[0]
            ids,results=zip(*[(i,row) for i,profile in zip(ids,profiles) for row in profile.values()])
        else:
            results=self.model.predict_many(smiles,mode if mode in ('fast','compact') else 'precision')
        if path:
            if target and not experiment:
                for row in results:
                    if 'error' not in row:row.update(screening_target(row,target))
            if mode=='graph' and not experiment and self.calibrator is not None:
                results=[self.calibrator.apply(r) if r.get('endpoint')==self.calibrator.endpoint else r for r in results]
            write_csv(path,ids,results)
            return f'批量完成   ·   {len(results)} 条中 {sum("error" in r for r in results)} 条未预测。已保存至 {path}'
        return results[0]

    def submit(self,pairs,path=None,experiment=''):
        if self.job:return
        target=self.target.text().strip() if not experiment else ''
        if target:
            try:
                if not 0<float(target)<float('inf'):raise ValueError
            except ValueError:
                self.status.setText('请输入大于零的目标浓度或清空该栏。')
                self.target.setFocus()
                return
        self.error_msg=''
        self.set_busy(True)
        note='精细模式在 CPU 上可能需要数分钟。' if self.mode.currentData() in ('precision','previous','original') else ''
        self.status.setText(f'正在本地处理 {len(pairs)} 个结构。'+note)
        self.job=self.pool.submit(self.process,pairs,self.mode.currentData(),self.device_box.currentData(),path,target,experiment)
        self.timer.start()

    def estimate(self):
        smi=self.input.text().strip()
        if not smi:self.status.setText('请先输入 SMILES。');return
        self.submit([(1,smi)])

    def batch(self):
        if self.job:return
        experiment=''
        if self.mode.currentData()=='graph':
            kinds=['六项 logS','pH 7.4 筛选','纯水温度趋势（无实测参考，间隔 5 °C）']
            selected,ok=QInputDialog.getItem(self,'批量导入 CSV','选择输出内容',kinds,0,False)
            if not ok:return
            experiment=['','screen74','temperature'][kinds.index(selected)]
        src,_=QFileDialog.getOpenFileName(self,'读取 SMILES 表',str(ROOT),'CSV (*.csv)')
        if not src:return
        try:pairs=read_csv(src)
        except Exception as e:self.status.setText('无法读取文件。'+str(e));return
        target=self.path_for(Path(src).stem+'-MolAstria.csv')
        if target:self.submit(pairs,target,experiment)

    def finish(self):
        if self.job is None or not self.job.done():return
        self.timer.stop()
        try:
            result=self.job.result()
            if isinstance(result,tuple) and result[0]=='calibration':
                self.calibrator=result[1]
                p=self.calibrator.params
                self.calibration_button.setText('清除校准 · '+SHORT[self.calibrator.endpoint])
                if self.profile_data:self.display(self.profile_data[self.selected],self.example)
                self.status.setText(f"校准完成   ·   偏差校正 {p['n_offset']} 例，区间校准 {p['n_interval']} 例。仅用于相同实验条件，示例不套用校正。")
            elif isinstance(result,str):self.status.setText(result)
            else:
                self.status.setText('预测完成，结果可导出为 CSV。')
                if 'auto' in result:self.show_profile(result)
                else:self.display(result)
        except Exception as e:
            self.error_msg=str(e)
            self.status.setText('未完成。'+str(e)[:160])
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
    if not all((MODEL_DIR/sub/'model.json').is_file() for sub in ('v13','v14')) or not (ROOT/'results/example-1.4.json').is_file():
        QMessageBox.warning(None,'MolAstria','请先完整解压 1.4 应用及模型包。')
        return 1
    window=Window()
    window.show()
    return app.exec()
if __name__=='__main__':sys.exit(main())
