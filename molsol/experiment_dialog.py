"""On-device views of the protocol screen and the conditional water temperature calculation."""
from PySide6.QtCore import Qt, QRectF, QPointF
from PySide6.QtGui import QPainter, QPen, QColor, QPainterPath
from PySide6.QtWidgets import (QDialog, QWidget, QScrollArea, QLineEdit, QDoubleSpinBox,
                               QComboBox, QProgressBar, QSizePolicy, QApplication)
from .desktop import INK, MUTED, TEAL, STYLE, text, card, box, button, rule
from .common import MODEL_DIR, load
from .cli import write_csv
from .temperature import temperature_curve

AMBER = '#8a5117'
STYLE_EXTRA = '''
QDialog {background:#f2f5f4;}
QProgressBar {border:none; background:#e6efed; border-radius:5px;}
QProgressBar::chunk {background:#147f77; border-radius:5px;}
QDoubleSpinBox {padding:6px 8px; border:1px solid #acc2bf; border-radius:7px; background:white; min-height:22px;}
'''


class ExperimentDialog(QDialog):
    def __init__(self, parent, heading, detail):
        super().__init__(parent)
        self.setWindowTitle('MolAstria 1.4   ·   '+heading)
        self.setStyleSheet(STYLE+STYLE_EXTRA)
        self.setMinimumSize(620, 485)
        available = QApplication.primaryScreen().availableGeometry()
        self.resize(min(760, available.width()-40), min(722, available.height()-62))
        layout = box(gap=10, margins=(18, 16, 18, 15))
        self.setLayout(layout)
        line = box(True)
        line.addWidget(text(heading, 22, INK, True))
        line.addStretch()
        line.addWidget(text('MolAstria   /   1.4', 14, TEAL, True))
        layout.addLayout(line)
        layout.addWidget(text(detail, 13, MUTED, wrap=True))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        target = QWidget()
        target.setObjectName('page')
        scroll.setWidget(target)
        self.body = box(gap=10, margins=(0, 0, 4, 0))
        target.setLayout(self.body)
        layout.addWidget(scroll, 1)
        actions = box(True)
        self.feedback = text('', 12, MUTED, wrap=True)
        actions.addWidget(self.feedback, 1)
        self.download = button('导出 CSV', self.export, 'primary')
        self.download.setAutoDefault(False)
        self.download.setMinimumWidth(112)
        actions.addWidget(self.download)
        actions.addWidget(button('关闭', self.accept))
        layout.addLayout(actions)
        self.row = None

    def section(self, dark=False):
        frame, inner = card('banner' if dark else 'card', gap=8, pad=16)
        self.body.addWidget(frame)
        return inner

    def export(self):
        if not self.row or 'error' in self.row:
            return
        name = 'MolAstria-'+self.row['endpoint']+'.csv'
        dest = self.parent().path_for(name)
        if not dest:
            return
        try:
            write_csv(dest, [1], [self.row])
            self.feedback.setText('已导出当前结果。')
            self.feedback.setToolTip(dest)
        except (OSError, ValueError) as exc:
            self.feedback.setText(str(exc)[:120])


class ScreenDialog(ExperimentDialog):
    def __init__(self, result, parent):
        super().__init__(parent, 'pH 7.4 筛选', 'PubChem AID 1996   ·   PBS 缓冲液   ·   2% DMSO   ·   初始浓度 200 µmol/L')
        self.row = result
        self.feedback.setText('仅适用于该筛选方案，不能代替平衡溶解度。')
        if 'error' in result:
            self.section().addWidget(text(result['message'], 16, AMBER, True, True))
            self.body.addStretch()
            self.download.setEnabled(False)
            return
        top = self.section(True)
        top.addWidget(text('达到 10 mg/L 的预测概率', 14, '#bbebe3', True))
        head = box(True)
        main = result['p_ge_10_mg_L']
        head.addWidget(text(f"{main:.1%}" if main is not None else "超出报告范围", 36, 'white', True))
        head.addStretch()
        right = box(gap=4)
        right.addWidget(text('质量浓度报告上限', 12, '#bbebe3'))
        right.addWidget(text(f"{result['protocol_ceiling_mg_L']:.2f} mg/L", 18, 'white', True))
        head.addLayout(right)
        top.addLayout(head)
        top.addWidget(text(f"分子量 {result['molar_mass']:.2f} g/mol    ·    概率校准 {result['probability_n']:,} 个分子",
                           13, '#d3ede9', wrap=True))
        card1 = self.section()
        card1.addWidget(text('不同实验目标的达标概率', 16, INK, True))
        for item in result['thresholds']:
            line = box(True, 11)
            label = text(f"≥ {item['mg_L']:g} mg/L", 14, INK, True)
            label.setFixedWidth(105)
            line.addWidget(label)
            if item['applicable']:
                bar = QProgressBar()
                bar.setRange(0, 1000)
                bar.setFixedHeight(10)
                bar.setAccessibleName(label.text()+' 达标概率')
                bar.setTextVisible(False)
                bar.setValue(round(item['p_ge']*1000))
                line.addWidget(bar, 1)
                val = text(f"{item['p_ge']:.1%}", 15, TEAL, True)
                val.setFixedWidth(66)
                val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                line.addWidget(val)
            else:
                line.addWidget(text(f"对应 {item['uM']:.1f} µmol/L，超出报告范围", 13, AMBER, True, True), 1)
            card1.addLayout(line)
        m = result['thresholds'][1]
        if m['diagnostic_n']:
            n, pos = m['diagnostic_n'], m['diagnostic_positive']
            card1.addWidget(rule())
            card1.addWidget(text(f"独立校准样本中，10 mg/L 预测概率在 {m['bin_lower']:.0%} 至 {m['bin_upper']:.0%} 的组有 "
                                 f"{n:,} 个分子，其中 {pos:,} 个实测达标（{pos/n:.1%}）。",
                                 13, MUTED, wrap=True))
        desc = self.section()
        desc.addWidget(text('检测范围内的读数', 16, INK, True))
        desc.addWidget(text(f"{result['clipped_uM']:.2f} µmol/L     ·     标称 90% 区间  "
                            f"{result['clipped_lower90_uM']:.2f} 至 {result['clipped_upper90_uM']:.2f} µmol/L", 15, TEAL, True, True))
        desc.addWidget(text('模型将读数限制在 3–140 µmol/L。接近边界时，真实值可能在范围以外。'
                            '该区间在原方案测试集上覆盖 92.5%，在 NCATS 外部样本上覆盖 86.1%。', 13, MUTED, wrap=True))
        desc.addWidget(rule())
        desc.addWidget(text(f"筛选近邻   CID {result['nearest_pubchem_cid']}     ·     Tanimoto {result['max_tanimoto']:.3f}"
                            + ('     ·     已见骨架' if result['known_scaffold'] else '     ·     新骨架'), 13, TEAL, True, True))
        if result['warnings'][:-2]:
            desc.addWidget(text(' '.join(result['warnings'][:-2]), 13, AMBER, wrap=True))
        self.body.addStretch()


class CurvePlot(QWidget):
    def __init__(self):
        super().__init__()
        self.row = None
        self.at = 37.
        self.setMinimumHeight(186)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName('随温度变化的 ΔlogS，横轴单位为摄氏度')

    def plot(self, row, target):
        self.row, self.at = row, target
        self.update()

    def paintEvent(self, event):
        if not self.row:
            return
        pts = self.row['points']
        a = min(t['delta_logS'] for t in pts)
        b = max(t['delta_logS'] for t in pts)
        gap = max(.04, (b-a)*.12)
        a, b = a-gap, b+gap
        left, right = 68., self.width()-23.
        top, base = 18., self.height()-30.
        def point(t, z):
            return QPointF(left+(right-left)*(t-10.)/50., base-(z-a)/(b-a)*(base-top))
        def pos(t):
            return point(t['temperature_C'], t['delta_logS'])
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        font = p.font()
        font.setPixelSize(12)
        p.setFont(font)
        for i in range(5):
            z = a+i*(b-a)/4.
            y = point(10., z).y()
            p.setPen(QPen(QColor('#dbe8e5'), 1.))
            p.drawLine(point(10., z), point(60., z))
            p.setPen(QColor(MUTED))
            p.drawText(QRectF(0, y-10, left-10, 20), Qt.AlignRight | Qt.AlignVCenter, f'{z:+.2f}')
        for x in range(10,61,10):
            p.drawText(QRectF(point(x, a).x()-23, base+5, 46, 21), Qt.AlignCenter, f'{x}°C')
        p.setPen(QPen(QColor('#94aea8'), 1., Qt.DashLine))
        p.drawLine(point(10., 0.), point(60., 0.))
        p.drawLine(point(self.at, a), point(self.at, b))
        for outside in (False, True):
            line = QPainterPath()
            connected = False
            for previous, current in zip(pts, pts[1:]):
                extra = 'extrapolation' in (previous['method'], current['method'])
                if extra != outside:
                    connected = False
                    continue
                if not connected:
                    line.moveTo(pos(previous))
                line.lineTo(pos(current))
                connected = True
            p.setPen(QPen(QColor('#b87829' if outside else TEAL), 2.7,
                          Qt.DashLine if outside else Qt.SolidLine, Qt.RoundCap))
            p.drawPath(line)
        for dot in pts:
            if dot['anchor_supplied'] or dot['temperature_C'] == self.at:
                p.setPen(QPen(QColor('white'), 2.))
                p.setBrush(QColor('#c97c29' if dot['anchor_supplied'] else '#00685e'))
                p.drawEllipse(pos(dot), 6., 6.)
        p.end()


class TemperatureDialog(ExperimentDialog):
    def __init__(self, water, parent):
        super().__init__(parent, '纯水温度趋势', '10–60 °C   ·   同一分子、同一固体形式和实验条件   ·   探索性估计')
        self.water = water
        self.model = load(MODEL_DIR/'v14'/'model.json')['thermal']
        line = box(True, 10)
        self.source = QComboBox()
        self.source.addItems(['无实测值，估计 25 °C 起点', '有一个实测参考点', '有两个实测参考点'])
        self.source.setAccessibleName('参考值来源')
        line.addWidget(self.source, 1)
        line.addWidget(text('目标温度', 13, MUTED))
        self.target = self.spin(37., '目标温度')
        line.addWidget(self.target)
        options = self.section()
        options.addLayout(line)
        self.editors = []
        for j,t in enumerate([25.,45.]):
            title = '参考点一' if not j else '参考点二'
            part = QWidget()
            fields = box(True, 8)
            part.setLayout(fields)
            fields.addWidget(text(title, 13, INK, True))
            temp = self.spin(t, title+'温度')
            fields.addWidget(temp)
            fields.addWidget(text('实测 logS', 13, MUTED))
            val = QLineEdit()
            val.setPlaceholderText('实测 log₁₀(mol/L)')
            val.setAccessibleName(title+'实测 logS')
            val.textChanged.connect(self.refresh)
            fields.addWidget(val, 1)
            self.editors.append((part, temp, val))
            options.addWidget(part)
        self.hint = text('', 13, AMBER, wrap=True)
        options.addWidget(self.hint)
        top = self.section(True)
        self.summary = text('', 23, 'white', True, True)
        self.scale = text('', 14, '#c6eee7', wrap=True)
        top.addWidget(self.summary)
        top.addWidget(self.scale)
        desc = self.section()
        self.chart = CurvePlot()
        desc.addWidget(text('相对起点的变化量   /   ΔlogS', 15, INK, True))
        desc.addWidget(self.chart, 1)
        self.caution = text('', 13, MUTED, wrap=True)
        desc.addWidget(self.caution)
        self.feedback.setText('导出 10–60 °C 每 1 °C 的结果，以及参考点和目标点。')
        self.source.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def spin(self, default, label):
        w = QDoubleSpinBox()
        w.setRange(10., 60.)
        w.setDecimals(2)
        w.setSuffix(' °C')
        w.setValue(default)
        w.setAccessibleName(label)
        w.valueChanged.connect(self.refresh)
        return w

    def refresh(self, *_):
        count = self.source.currentIndex()
        temperature = self.target.value()
        for idx,(w,_,_) in enumerate(self.editors):
            w.setVisible(idx < count)
        reference = 25. if not count else self.editors[0][1].value()
        second = self.editors[1][1].value() if count == 2 else None
        try:
            values = [float(self.editors[i][2].text().strip()) for i in range(count)]
            points = set(range(10, 61)) | {temperature, reference}
            if second is not None:
                points.add(second)
            self.row = temperature_curve(self.water, self.model['intercept'], self.model, sorted(points),
                                         reference, values[0] if count else None, second,
                                         values[1] if count == 2 else None)
        except (ValueError, OverflowError):
            self.row = None
            self.download.setEnabled(False)
            self.summary.setText('请补全实测参考值')
            self.scale.setText('请输入有限的 logS 数值（−30 至 2）。双点模式的温差至少为 10 °C。')
            self.chart.plot(None, temperature)
            self.caution.clear()
            self.hint.setText('请用实测的 log₁₀(mol/L)，不能直接填写 mg/L。')
            return
        result = next(q for q in self.row['points'] if q['temperature_C']==temperature)
        self.download.setEnabled(True)
        self.chart.plot(self.row, temperature)
        mass = '极高浓度，需复核' if result['mg_L'] is None else f"{result['mg_L']:.3g} mg/L"
        self.summary.setText(f"{temperature:g} °C     ΔlogS  {result['delta_logS']:+.3f}     logS  {result['logS']:.3f}")
        bounds = '实测参考点' if result['anchor_supplied'] else ('校准样本不足' if result['lower90'] is None else
                 f"标称 90% 区间  {result['lower90']:.2f} 至 {result['upper90']:.2f} logS")
        self.scale.setText(mass+'     ·     '+bounds)
        self.hint.setText(('缺少参考实测值，绝对浓度区间很宽。建议主要参考变化方向。' if not count else
                           '参考值视为准确，结果不包含实测误差。验证时首个参考点在 20–30 °C。'))
        if count == 2:
            caption='橙色圆点为实测值，虚线为两点以外的外推。'
        else:
            caption='使用 107 个拟合分子的共同斜率，未建模晶型或相变。'
        self.caution.setText(caption+' 区间仅由 14 个独立分子校准，不能保证个体覆盖。')
        self.caution.setToolTip('\n'.join(self.row['warnings']))
