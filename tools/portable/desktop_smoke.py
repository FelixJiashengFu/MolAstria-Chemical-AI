"""Exercise the shipped portable desktop, with an isolated Qt test surface."""
import os,sys,time,csv,tempfile
from pathlib import Path
os.environ['QT_QPA_PLATFORM']='offscreen'
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt
from molsol import desktop
from molsol.lab_dialog import LabDialog
from molsol.ph_dialog import ScenarioDialog
from molsol.common import ROOT,load
def main():
    app=QApplication([])
    w=desktop.Window()
    w.show()
    QTest.qWait(180)
    def click(button):
        assert button.isVisible() and button.isEnabled()
        QTest.mouseClick(button,Qt.LeftButton);app.processEvents()
    def done():
        now=time.monotonic()
        while w.job is not None:
            time.sleep(.025)
            app.processEvents()
            if time.monotonic()-now>100:raise TimeoutError('Desktop stalled')
        if w.error_msg:raise ValueError(w.error_msg)
        QTest.qWait(160)
    assert w.device_box.count()==1 and w.mode.count()==2
    w.target.setText('10')
    click(w.run_button)
    done()
    assert not w.example
    assert w.screen_data and w.sample['model_version']=='1.4'
    for ep,v in load(ROOT/'results/example-1.4.json').items():
        if ep=='screen74':
            assert abs(w.screen_data['p_ge_10_mg_L']-v['p_ge_10_mg_L'])<.0001
            continue
        click(w.tabs[ep])
        assert abs(w.sample['logS']-v['logS'])<.001
    click(w.tabs['intrinsic'])
    d=ScenarioDialog(w.sample,w)
    d.show();d.kind.setCurrentIndex(2);d.pka.setText('7.4');d.span.setValue(.2)
    assert len(d.curve.points)==141
    d.close()
    lab=LabDialog(w.sample,w)
    lab.show();lab.mp.setText('150');lab.lp.setText('1.5');lab.estimate()
    assert lab.export.isEnabled()
    lab.close()
    with tempfile.TemporaryDirectory() as folder:
        out=Path(folder)/'结果.csv'
        w.submit([('one','CCO'),('two','CCO.O')],str(out));done()
        with out.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        assert len(rows)==12 and sum(bool(r['error']) for r in rows)==6
    if len(sys.argv)>1:w.grab().save(sys.argv[1])
    w.close()
    print('Portable Qt smoke passed, six views, batch and optional measurements.')
if __name__=='__main__':main()
