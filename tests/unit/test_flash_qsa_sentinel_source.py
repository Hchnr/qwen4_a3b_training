"""CPU source-level condition check, not a real model/backend result."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, main, skipUnless

SOURCE=Path('/tmp/qwen4-kickoff-megatron/megatron/bridge/models/qwen/qwen4_exp/modeling/qsa.py')


@skipUnless(SOURCE.is_file(),'pinned Megatron source not present')
class TestPinnedSentinelSource(TestCase):
    def test_physical_bound_and_proxy_budget(self):
        source=SOURCE.read_bytes()
        self.assertEqual(hashlib.sha256(source).hexdigest(),
                         'b99ef4b07bc97232bbd4dd2cd5bcd99fb8b62c29f1227a3076f4f2c2ef406fab')
        tree=ast.parse(source)
        cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='QwenSparseSelfAttention')
        method=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='_can_skip_indexer')
        future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
        scope={'get_pg_size':lambda group:group,'resolve_cp_group':lambda group,packed:group}
        module=ast.fix_missing_locations(ast.Module(body=[future,method],type_ignores=[]))
        exec(compile(module,str(SOURCE),'exec'),scope)
        check=scope['_can_skip_indexer']
        model=SimpleNamespace(config=SimpleNamespace(qsa_force_sparse=False,sequence_parallel=False),
            indexer=SimpleNamespace(block_topk=512,compress_ratio=4),pg_collection=SimpleNamespace(cp=1,tp=1))
        def hidden(length): return SimpleNamespace(shape=(length,1,128))
        self.assertTrue(check(model,hidden(2048),None))
        self.assertTrue(check(model,hidden(2051),None))
        self.assertFalse(check(model,hidden(2052),None))
        model.indexer.block_topk=16
        self.assertFalse(check(model,hidden(96),None))
        self.assertFalse(check(model,hidden(2048),None))
        model.config.qsa_force_sparse=True
        model.indexer.block_topk=512
        self.assertFalse(check(model,hidden(2048),None))


if __name__=='__main__': main()
