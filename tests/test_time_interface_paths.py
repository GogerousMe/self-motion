import hashlib,json,sys,tempfile,unittest
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'tools'))
import time_interface_acceptance as protocol
class PortableFreezeTests(unittest.TestCase):
    def test_historical_windows_key_resolves_without_editing_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);file=base/'configs/nested/item.json';file.parent.mkdir(parents=True);file.write_bytes(b'fixed');contract=base/protocol.FREEZE;contract.parent.mkdir(parents=True,exist_ok=True);contract.write_text(json.dumps(dict(files_sha256={'configs\\nested\\item.json':hashlib.sha256(b'fixed').hexdigest()})),encoding='utf-8');old=protocol.ROOT;protocol.ROOT=base
            try:
                self.assertEqual(len(protocol.verify_freeze()['files_sha256']),1)
                file.write_bytes(b'changed')
                with self.assertRaises(ValueError):protocol.verify_freeze()
            finally:protocol.ROOT=old
    def test_linux_separator_normalization(self):
        key='configs\\airsim\\capture.json';normalized=PurePosixPath(key.replace('\\','/'));self.assertEqual(normalized.parts,('configs','airsim','capture.json'))
if __name__=='__main__':unittest.main()
