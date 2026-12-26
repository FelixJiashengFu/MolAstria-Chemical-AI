"""Supplemental lab-input estimate. Showing this dialog never changes the graph result."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog,QLabel,QPushButton,QLineEdit,QFileDialog,QMessageBox
from .desktop import text,box,card,button,rule,TEAL,MUTED
from .cli import write_csv

class LabDialog(QDialog):
    def __init__(self,row,parent=None):
        super().__init__(parent)
        self.row=row
        self.model=None
        self.value=None
        self.setWindowTitle('物性辅助估计  ·  本征溶解度')
        self.resize(600,430)
        lay=box(gap=12,margins=(22,20,22,20));self.setLayout(lay)
        lay.addWidget(text('使用熔点和中性 logP 估计 S₀',20,TEAL,True))
        lay.addWidget(text('请使用同一分子的独立物性数据。需要中性形态的辛醇 / 水分配系数，不能用特定 pH 下的 logD 代替。',13,MUTED,wrap=True))
        form=box(True,10)
        self.mp=QLineEdit();self.mp.setPlaceholderText('熔点 / °C');self.mp.setAccessibleName('熔点，摄氏度')
        self.lp=QLineEdit();self.lp.setPlaceholderText('中性 logP');self.lp.setAccessibleName('中性 logP')
        form.addWidget(text('熔点 °C',13,MUTED));form.addWidget(self.mp,1)
        form.addWidget(text('中性 logP',13,MUTED));form.addWidget(self.lp,1)
        form.addWidget(button('计算',self.estimate,'primary'));lay.addLayout(form)
        pane,body=card(gap=8,pad=16)
        body.addWidget(text('本征 logS₀   /   log₁₀(mol/L)',13,MUTED))
        values=box(True,12)
        self.graph=text(f"{row['logS']:.3f}",23,TEAL,True)
        self.formula=text('—',23,TEAL,True)
        self.assisted=text('—',23,TEAL,True)
        for title,field in [('仅分子结构',self.graph),('通用溶解度方程',self.formula),('物性辅助模型',self.assisted)]:
            col=box(gap=4)
            col.addWidget(text(title,13,MUTED));col.addWidget(field)
            values.addLayout(col,1)
        body.addLayout(values)
        body.addWidget(rule())
        self.details=text('',14,TEAL,True,True);body.addWidget(self.details)
        lay.addWidget(pane)
        self.msg=text('',13,MUTED,wrap=True);lay.addWidget(self.msg)
        lay.addWidget(text('该模型的区间目标为 90%，在 SolCbio3 的 874 条历史测试记录上实际覆盖 75.7%。请结合实测条件判断。',13,'#8d531e',wrap=True))
        buttons=box(True,12)
        self.export=button('导出对照 CSV',self.save);buttons.addWidget(self.export)
        buttons.addStretch();buttons.addWidget(button('关闭',self.accept));lay.addLayout(buttons)
        for v in (self.mp,self.lp):
            v.textChanged.connect(self.clear);v.returnPressed.connect(self.estimate)
        for b in self.findChildren(QPushButton):b.setAutoDefault(False)
        self.clear()
    def clear(self,*_):
        self.value=None
        self.assisted.setText('—');self.formula.setText('—')
        self.details.setText('填写两项物性后生成独立估计。')
        self.msg.setText('计算方程时，低于 25 °C 的熔点按液体处理。附加物性不会改写原结构预测。')
        self.export.setEnabled(False)
    def estimate(self):
        try:
            from .assisted import LabPredictor,check_inputs
            mp,lp=check_inputs(self.mp.text(),self.lp.text())
            if self.model is None:self.model=LabPredictor()
            v=self.model.estimate(self.row,mp_c=mp,logp=lp)
        except (OSError,ValueError,RuntimeError) as e:
            self.clear();self.msg.setText('请检查两项输入和模型文件。'+str(e)[:110]);return
        self.value=v
        self.assisted.setText(f"{v['assisted_logS']:.3f}")
        self.formula.setText(f"{v['gse_logS']:.3f}")
        self.details.setText(f"辅助模型区间  {v['assisted_lower90']:.2f} 至 {v['assisted_upper90']:.2f}    ·    {v['assisted_mg_L']:.3g} mg/L")
        self.msg.setText(' '.join(v['notes'][1:]) or '辅助模型使用两项物性和结构。输入数值位于训练样本范围内。')
        self.export.setEnabled(True)
    def save(self):
        if self.value is None:return
        path,_=QFileDialog.getSaveFileName(self,'另存为新文件','MolAstria-S0.csv','CSV (*.csv)')
        if not path:return
        try:
            v=dict(self.value,notes=self.value['notes']+['SolCbio3 历史面板中目标 90% 区间只覆盖 75.7%。'])
            write_csv(path,[1],[dict(self.row,assisted=v)])
        except OSError as e:QMessageBox.warning(self,'无法导出',str(e))
