"""Regression contracts for isolated GA attempt identity and pinning."""
import hashlib
import importlib.util
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('flash_ga_builder',ROOT/'tools/experimental/diagnostic_supervision/build_ga_attempt.py')
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
TEMPLATE=Path('/tmp/flash-ga4-omp16-c22')
# This branch changes local_preflight; baseline builder tests must use the
# actual, pinned c26 components rather than the new precast overlay.
COMPONENTS=Path('/tmp/flash-ga4-omp16-c26/run')


class GaAttemptBuilderTest(unittest.TestCase):
    def test_exact_identity_replacement_never_changes_hex_pin(self):
        pin='50698765c25be89e0dc239606efa408c8a924c40b072413bf61ec25deea38c75'
        text='base=/tmp/flash-ga4-omp16-c23\nsession=ga4-omp16-c23\npin='+pin+'\n'
        text=builder.replace_exact(text,'/tmp/flash-ga4-omp16-c23','/tmp/flash-ga4-omp16-c24',count=1,label='path')
        text=builder.replace_exact(text,'ga4-omp16-c23','ga4-omp16-c24',count=1,label='session')
        self.assertIn('pin='+pin,text)
        self.assertNotIn('0dc249',text)
        with self.assertRaises(ValueError):builder.replace_exact(text,'/tmp/flash-ga4-omp16-c23','x',count=1,label='path')

    def test_ga_pin_verifier_rejects_one_nibble_mismatch(self):
        with tempfile.TemporaryDirectory(dir='/tmp') as d:
            base=Path(d);(base/'audit').mkdir()
            filenames=('source.sha256','node0-manifest.sha256','node1-manifest.sha256')
            pins={}
            for name in filenames:
                (base/'audit'/name).write_text(name+'\n');pins[name]=builder.sha(base/'audit'/name)
            (base/'preflight-node.sh').write_text('\n'.join([
                '--ga-source-sha256 '+pins[filenames[0]],'--ga-node0-sha256 '+pins[filenames[1]],
                '--ga-node1-sha256 '+pins[filenames[2]]])+'\n')
            (base/'start-node.sh').write_text('\n'.join([
                'export QWEN_FLASH_GA_SOURCE_SHA256='+pins[filenames[0]],
                'export QWEN_FLASH_GA_NODE0_SHA256='+pins[filenames[1]],
                'export QWEN_FLASH_GA_NODE1_SHA256='+pins[filenames[2]]])+'\n')
            with patch.object(builder,'GA_PIN_SHA',pins):
                builder.validate_ga_pins(base)
                p=base/'preflight-node.sh';text=p.read_text();wrong=('0' if pins[filenames[1]][0]!='0' else '1')+pins[filenames[1]][1:]
                p.write_text(text.replace(pins[filenames[1]],wrong))
                with self.assertRaisesRegex(ValueError,'GA pin mismatch'):builder.validate_ga_pins(base)

    @unittest.skipUnless(TEMPLATE.is_dir() and COMPONENTS.is_dir(),'original verified c22/c26 artifacts unavailable')
    def test_real_template_build_preserves_data_pins_and_training_source(self):
        with tempfile.TemporaryDirectory(prefix='ga-build-test-',dir='/tmp') as d:
            dest=Path(d)/'flash-ga4-omp16-c26'
            result=builder.build(TEMPLATE,dest,COMPONENTS,old_id='c22',new_id='c26',
                old_data_port=39541,old_admit_port=39542,new_data_port=39581,new_admit_port=39582)
            self.assertEqual(result['status'],'PASS');self.assertTrue(result['ga_pins_verified'])
            self.assertTrue(result['training_source_and_config_unchanged'])
            self.assertFalse(result['credentials_created']);self.assertFalse(result['go_created'])
            before=builder.manifest_entries(TEMPLATE/'run');after=builder.manifest_entries(dest/'run')
            for name in before:
                if name.startswith(('src/','configs/')):self.assertEqual(before[name],after[name],name)
            for name,want in builder.COMPONENT_SHA.items():self.assertEqual(after[name],want)
            builder.validate_ga_pins(dest)
            self.assertIn('0dc239606', (dest/'preflight-node.sh').read_text())
            self.assertFalse((dest/'run/diagnostic-peer-token').exists())
            self.assertFalse(any(dest.glob('launch-go-admitted-*')))

    @unittest.skipUnless(TEMPLATE.is_dir() and COMPONENTS.is_dir(),'original verified c22/c26 artifacts unavailable')
    def test_tampered_outer_script_and_manifest_fail_before_build(self):
        with tempfile.TemporaryDirectory(prefix='ga-template-test-',dir='/tmp') as d:
            template=Path(d)/'flash-ga4-omp16-c22';shutil.copytree(TEMPLATE,template)
            script=template/'proof-node.sh';script.write_text(script.read_text()+'\n# tampered\n')
            with self.assertRaisesRegex(ValueError,'outer script digest mismatch'):
                builder.validate_outer(template,expected_manifest_sha=builder.TEMPLATE_OUTER_SHA)
            manifest=template/'outer-files.sha256';lines=[]
            for line in manifest.read_text().splitlines():
                digest,name=line.split('  ',1)
                lines.append((builder.sha(script) if name=='proof-node.sh' else digest)+'  '+name)
            manifest.write_text('\n'.join(lines)+'\n')
            with self.assertRaisesRegex(ValueError,'outer template manifest digest mismatch'):
                builder.validate_outer(template,expected_manifest_sha=builder.TEMPLATE_OUTER_SHA)

    @unittest.skipUnless(TEMPLATE.is_dir() and COMPONENTS.is_dir(),'original verified c22/c26 artifacts unavailable')
    def test_tampered_helper_fails_before_destination_creation(self):
        with tempfile.TemporaryDirectory(prefix='ga-build-test-',dir='/tmp') as d:
            root=Path(d);components=root/'components';components.mkdir()
            for name in builder.COMPONENT_SHA:shutil.copy2(COMPONENTS/name,components/name)
            with (components/'signal_sender_snapshot.py').open('a') as f:f.write('\n# tampered\n')
            dest=root/'flash-ga4-omp16-c26'
            with self.assertRaisesRegex(ValueError,'diagnostic component mismatch'):
                builder.build(TEMPLATE,dest,components,old_id='c22',new_id='c26',
                    old_data_port=39541,old_admit_port=39542,new_data_port=39581,new_admit_port=39582)
            self.assertFalse(dest.exists())


if __name__=='__main__':unittest.main()
