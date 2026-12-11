"""Pruebas finales seguras: sin entrenamiento, Test predictivo ni benchmarks.

Ejecutar con env/Scripts/python.exe -B scripts/test_final_review.py.
Se seleccionan casos existentes sin ejecutar sus bloques __main__ ni el smoke CLI.
Los temporales propios se crean bajo el directorio aprobado de OpenCode.
"""
import ast
import contextlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
TEMP=Path.home()/'AppData/Local/Temp/opencode'
tempfile.tempdir=str(TEMP)
import numpy as np
import torch
from PIL import Image
from src.classification.classifier import AppleClassifier
from src.classification.fixed_dataset import FixedPartitions,read_csv,sha256
from src.classification.experiment import load_checkpoint
from src.pipeline import ApplePipeline
from src.detection.detector import Detection
import test_experimental_protocol as protocol
from test_group_split import GroupSplitTests
from test_thesis_runner import RunnerTests
from test_resnet18_extension_runner import ExtensionRunnerTests


class FinalIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.selected=json.loads((ROOT/'docs/tesis/modelo_seleccionado.json').read_text(encoding='utf-8'))
        cls.path=ROOT/cls.selected['checkpoint']
        cls.classifier=AppleClassifier(str(cls.path),device='cpu')

    def test_selected_identity_and_unchanged_architecture(self):
        s=self.selected;c=self.classifier.config
        self.assertEqual(sha256(self.path),s['checkpoint_sha256'])
        self.assertEqual(sha256(ROOT/s['configuration']),s['configuration_sha256'])
        self.assertEqual((s['run_id'],c['arch'],c['color'],c['input_size'],c['train_seed']),('E2_S43','custom_rgb','rgb',128,43))
        self.assertIsNone(c['normalize'])
        self.assertEqual(sum(p.numel() for p in self.classifier._model.parameters() if p.requires_grad),3304898)
        base=subprocess.check_output(['git','show','48ff427019b053c6da027f061dbc3ccd385550c3:src/classification/architectures.py'],cwd=ROOT,text=True)
        def executable_class(source):
            node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='CustomCNN')
            if isinstance(node.body[0],ast.Expr) and isinstance(node.body[0].value,ast.Constant) and isinstance(node.body[0].value.value,str):node.body.pop(0)
            return ast.dump(node)
        self.assertEqual(executable_class(base),executable_class((ROOT/'src/classification/architectures.py').read_text(encoding='utf-8')))

    def test_selected_BGR_contract_on_synthetic_image(self):
        y,x=np.mgrid[:83,:127]
        bgr=np.stack([(x+y)%256,(x*2+y)%256,(x+y*3)%256],axis=2).astype(np.uint8)
        label,confidence=self.classifier.predict(bgr)
        rgb=bgr[:,:,::-1].copy()
        tensor=self.classifier._transform(rgb).unsqueeze(0)
        self.assertEqual(tuple(tensor.shape),(1,3,128,128))
        self.assertGreaterEqual(float(tensor.min()),0);self.assertLessEqual(float(tensor.max()),1)
        with torch.no_grad():probs=self.classifier._model(tensor).softmax(1)[0]
        expected=int(probs.argmax())
        self.assertEqual(label,['fresh','rotten'][expected])
        self.assertAlmostEqual(confidence,float(probs[expected]),places=6)
        self.assertTrue(math.isfinite(confidence))

    def test_pipeline_track_then_crop_classify_annotate_without_camera_YOLO(self):
        calls=[];classifier=self.classifier
        class DetectorStub:
            def track(self,frame):
                calls.append('track')
                return [Detection(20,15,60,50,.9,47,'apple',7)]
        class ClassifierAdapter:
            def predict(self,crop):
                calls.append('predict')
                self.shape=crop.shape
                return classifier.predict(crop)
        wrapper=ClassifierAdapter();pipeline=ApplePipeline(DetectorStub(),wrapper)
        frame=np.full((80,100,3),160,dtype=np.uint8);original=frame.copy()
        annotated,detections=pipeline.process(frame)
        self.assertEqual(calls,['track','predict'])
        self.assertEqual(wrapper.shape,(45,50,3))  # Pad=5, not a new crop policy.
        self.assertTrue(np.array_equal(frame,original))
        self.assertFalse(np.array_equal(annotated,frame))
        self.assertEqual(detections[0].tracker_id,7)
        self.assertIn(detections[0].class_name,['fresh','rotten'])
        self.assertTrue(0<=detections[0].confidence<=1)

    def test_missing_or_tampered_sidecar_rejected_only_in_temporary_copy(self):
        before=sha256(self.path)
        with tempfile.TemporaryDirectory(prefix='final_review_') as folder:
            path=Path(folder)/'best.pt';shutil.copyfile(self.path,path)
            with self.assertRaises(ValueError):load_checkpoint(path,'cpu')
            side=Path(folder)/'best_config.json'
            config=dict(self.classifier.config);config['color']='hsv'
            side.write_text(json.dumps(config),encoding='utf-8')
            with self.assertRaises(ValueError):load_checkpoint(path,'cpu')
        self.assertEqual(sha256(self.path),before)

    def test_real_main_CLI_for_supported_sources_without_opening_them(self):
        from src.main import parse_args
        for source in ('webcam','usb','file'):
            argv=['src/main.py','--camera',source,'--classifier',self.selected['checkpoint'],'--model','yolov8n.pt']
            if source=='file':argv+=['--path',r'C:\ruta\video.mp4','--loop']
            with patch.object(sys,'argv',argv):
                parsed=parse_args()
            self.assertEqual(parsed.camera,source)
            self.assertEqual(parsed.classifier,self.selected['checkpoint'])


def run_safe_suite():
    # Explicit whitelist: no unittest discovery that might launch a training smoke.
    cases=[name for name in unittest.defaultTestLoader.getTestCaseNames(protocol.ProtocolTests)
           if name!='test_smoke_cli_checkpoint_eval_and_inference']
    suite=unittest.TestSuite()
    for cls in (GroupSplitTests,RunnerTests,ExtensionRunnerTests):suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    suite.addTests(protocol.ProtocolTests(name) for name in cases)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(FinalIntegrationTests))
    train_paths={(ROOT/r['ruta_relativa']).resolve() for r in FixedPartitions().rows['train']}
    real_open=Image.open;opened=[]
    def guarded_open(fp,*args,**kwargs):
        if isinstance(fp,(str,os.PathLike)):
            path=Path(fp).resolve()
            if path.is_relative_to(ROOT/'dataset'):
                if path not in train_paths:raise AssertionError('Non-training image access forbidden during final QA')
                opened.append(path.relative_to(ROOT).as_posix())
        return real_open(fp,*args,**kwargs)
    console=io.StringIO();start=time.perf_counter()
    with contextlib.redirect_stdout(console),contextlib.redirect_stderr(console),\
         patch('PIL.Image.open',side_effect=guarded_open),\
         patch('torch.optim.Adam.step',side_effect=AssertionError('Optimizer step forbidden in final QA')),\
         patch('torch.Tensor.backward',side_effect=AssertionError('Backward forbidden in final QA')),\
         patch('cv2.VideoCapture',side_effect=AssertionError('Physical camera/video access forbidden in final QA')):
        result=unittest.TextTestRunner(stream=console,verbosity=2).run(suite)
    return {'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'success':result.wasSuccessful(),
            'duration_seconds':time.perf_counter()-start,'excluded_training_smoke':'ProtocolTests.test_smoke_cli_checkpoint_eval_and_inference',
            'protocol_cases_executed':cases,'dataset_image_reads':opened,'test_or_real_val_images_read':False,
            'backward_or_Adam_updates_executed':False,'camera_or_YOLO_hardware_executed':False,
            'original_smoke_summary_not_rewritten':True,'console':console.getvalue()}


if __name__=='__main__':
    summary=run_safe_suite();print(summary['console'])
    print(json.dumps({k:v for k,v in summary.items() if k!='console'},indent=2))
    sys.exit(0 if summary['success'] else 1)
