"""Interactive ideal equilibrium scenario. No implicit pKa or ionization assignment."""
import math
from PySide6.QtCore import Qt,QRectF,QPointF
from PySide6.QtGui import QColor,QPainter,QPen,QPolygonF
from PySide6.QtWidgets import (QDialog,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QLineEdit,
                               QDoubleSpinBox,QSlider,QPushButton,QFileDialog,QMessageBox)
from .scenario import ph_scenario
from .cli import write_csv

class Curve(QWidget):
    def __init__(self):
        super().__init__()
        self.points=[]
        self.setMinimumHeight(240)
        self.setAccessibleName('pH 与理想 logS 曲线。阴影表示输入不确定性传播范围。')
    def paintEvent(self,event):
        p=QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        outer=QRectF(1,1,self.width()-2,self.height()-2)
        p.setPen(QPen(QColor('#d1e2de'),1));p.setBrush(QColor('#f8fbfa'))
        p.drawRoundedRect(outer,12,12)
        p.setPen(QColor('#496962'))
        if not self.points:
            p.drawText(outer,Qt.AlignCenter,'选择电离类型，输入 pKa 后显示曲线。')
            return
        a=math.floor(min(z['sensitivity_low'] for z in self.points))-.1
        b=math.ceil(max(z['sensitivity_high'] for z in self.points))+.1
        w=self.width()-78;h=self.height()-66
        def x(v):return 50+v*w/14
        def y(v):return 34+(b-v)*h/(b-a)
        font=p.font();font.setPixelSize(12);p.setFont(font)
        p.drawText(QRectF(16,7,100,18),Qt.AlignLeft,'理想 logS')
        p.drawText(QRectF(self.width()-228,7,210,18),Qt.AlignRight,'阴影为敏感性范围')
        for v in range(0,15,2):
            p.drawText(QRectF(x(v)-20,self.height()-25,40,20),Qt.AlignCenter,str(v) if v<14 else 'pH 14')
        for v in range(math.ceil(a),math.floor(b)+1,max(1,math.ceil((b-a)/6))):
            p.setPen(QPen(QColor('#d7e3e1'),1))
            p.drawLine(QPointF(50,y(v)),QPointF(50+w,y(v)))
            p.setPen(QColor('#48605d'))
            p.drawText(QRectF(2,y(v)-10,38,20),Qt.AlignCenter,str(v))
        def path(key):return [QPointF(x(r['pH']),y(r[key])) for r in self.points]
        p.setPen(Qt.NoPen);p.setBrush(QColor(36,157,138,40))
        p.drawPolygon(QPolygonF(path('sensitivity_low')+path('sensitivity_high')[::-1]))
        p.setBrush(Qt.NoBrush)
        line=path('ideal_logS')
        p.setPen(QPen(QColor('#087263'),2.8))
        p.drawPolyline(QPolygonF([v for v,r in zip(line,self.points) if not r['extreme_extrapolation']]))
        far=[v for v,r in zip(line,self.points) if r['extreme_extrapolation']]
        if far:
            p.setPen(QPen(QColor('#9d5523'),2.2,Qt.DashLine))
            p.drawPolyline(QPolygonF(far))
        px=x(self.pick['pH']);py=y(self.pick['ideal_logS'])
        p.setPen(QPen(QColor('#a56220'),1.5,Qt.DashLine))
        p.drawLine(QPointF(px,32),QPointF(px,34+h))
        p.setPen(QPen(QColor('#54341d'),1));p.setBrush(QColor('#ffbf67'))
        p.drawEllipse(QPointF(px,py),5,5)

class ScenarioDialog(QDialog):
    def __init__(self,row,parent=None):
        super().__init__(parent)
        self.row=row
        self.setWindowTitle('单元酸碱的理想 pH 情景')
        self.resize(720,578)
        layout=QVBoxLayout(self);layout.setContentsMargins(22,18,22,18);layout.setSpacing(12)
        def label(msg,style='color:#45635f;font-size:13px;'):
            w=QLabel(msg);w.setTextFormat(Qt.PlainText);w.setWordWrap(True);w.setStyleSheet(style);return w
        layout.addWidget(label(f"本征 logS₀  {row['logS']:.2f}      ·      理想平衡推演",'font-weight:650;font-size:20px;color:#123a39;'))
        layout.addWidget(label('输入已知 pKa。单元碱使用其共轭酸的 pKa。模型不推断电离类型或 pKa。'))
        if row.get('intrinsic_method')=='support_blend':
            layout.addWidget(label(f"专用模型 logS₀ {row['intrinsic_direct_logS']:.2f}。上方估计的水相校正权重为 {1-row['intrinsic_support']:.0%}，高权重时应先核实 S₀。",'color:#885120;font-size:13px;'))
        group=QHBoxLayout();layout.addLayout(group)
        self.kind=QComboBox();self.kind.setAccessibleName('电离类型')
        self.kind.addItem('选择电离类型',None);self.kind.addItem('单元酸','acid');self.kind.addItem('单元碱','base')
        group.addWidget(self.kind,2)
        group.addWidget(label('pKa'));self.pka=QLineEdit();self.pka.setPlaceholderText('已知值');self.pka.setAccessibleName('已知 pKa')
        group.addWidget(self.pka,1)
        group.addWidget(label('pKa ±'));self.span=QDoubleSpinBox();self.span.setRange(0,8);self.span.setSingleStep(.1)
        self.span.setAccessibleName('pKa 浮动幅度');group.addWidget(self.span,1)
        self.curve=Curve();layout.addWidget(self.curve,1)
        group=QHBoxLayout();layout.addLayout(group)
        group.addWidget(label('pH'))
        self.slider=QSlider(Qt.Horizontal);self.slider.setRange(0,140);self.slider.setValue(70);self.slider.setAccessibleName('情景 pH')
        group.addWidget(self.slider,1)
        self.ph=QDoubleSpinBox();self.ph.setRange(0,14);self.ph.setValue(7);self.ph.setDecimals(1);self.ph.setSingleStep(.1)
        self.ph.setAccessibleName('选定 pH');group.addWidget(self.ph)
        self.result=label('','font-weight:600;color:#00685e;font-size:15px;')
        layout.addWidget(self.result)
        layout.addWidget(label('虚线表示理想外推超过 1,500 g/L 的区段，不能视为可达浓度。曲线忽略成盐、聚集、活度与固相变化。阴影同时传播 S₀ 区间和 pKa 浮动，未经特定 pH 实验校准。'))
        group=QHBoxLayout();layout.addLayout(group)
        self.export=QPushButton('导出 141 个 pH 点');self.export.clicked.connect(self.save);group.addWidget(self.export)
        group.addStretch();finish=QPushButton('关闭');finish.clicked.connect(self.accept);group.addWidget(finish)
        self.slider.valueChanged.connect(lambda v:self.ph.setValue(v/10))
        self.ph.valueChanged.connect(lambda v:self.slider.setValue(round(10*v)))
        for sig in (self.ph.valueChanged,self.kind.currentIndexChanged,self.pka.textChanged,self.span.valueChanged):
            sig.connect(self.refresh)
        self.refresh()
    def refresh(self,*_):
        try:
            if not self.pka.text().strip() or not self.kind.currentData():raise ValueError('请填写电离类型与 pKa。')
            params=dict(kind=self.kind.currentData(),pka=self.pka.text().strip(),pka_span=self.span.value())
            pts=[ph_scenario(self.row,ph=k/10,**params) for k in range(141)]
            pick=pts[round(10*self.ph.value())]
            self.curve.points=pts;self.curve.pick=pick
            warning='   ·   极高浓度外推' if pick['extreme_extrapolation'] else ''
            self.result.setText(f"理想 logS {pick['ideal_logS']:.2f}    ·    敏感性范围 {pick['sensitivity_low']:.2f} 至 {pick['sensitivity_high']:.2f}{warning}")
        except ValueError as e:self.curve.points=[];self.result.setText(str(e))
        self.export.setEnabled(bool(self.curve.points))
        self.curve.update()
    def save(self):
        if not self.curve.points:return
        path,_=QFileDialog.getSaveFileName(self,'另存为新文件','MolAstria-ideal-pH.csv','CSV (*.csv)')
        if not path:return
        try:
            write_csv(path,range(1,142),[dict(self.row,scenario=z) for z in self.curve.points])
        except OSError as e:QMessageBox.warning(self,'无法导出',str(e))
