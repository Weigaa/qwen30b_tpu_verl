"""Metadata collection never imports a graph module or touches sleeping tensors."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS


ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('memory_audit_test',ROOT/'verl/utils/npu_memory_audit.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)


def test_missing_graph_module_does_not_import_it(monkeypatch):
    name='vllm_ascend.compilation.acl_graph'
    monkeypatch.delitem(sys.modules,name,raising=False)
    assert audit._graph_pool_metadata()==[]
    assert name not in sys.modules


def test_entries_are_not_reported_as_physical_bytes(monkeypatch):
    wrapper=NS(graph_pool=(0,9),concrete_aclgraph_entries={
        16:NS(aclgraph=object()),32:NS(aclgraph=None)})
    monkeypatch.setitem(sys.modules,'vllm_ascend.compilation.acl_graph',NS(_ACL_GRAPH_WRAPPERS=[wrapper]))
    row=audit._graph_pool_metadata()[0]
    assert row['pool_identity']=='(0, 9)'
    assert row['cached_entries']==2 and row['live_graph_objects']==1
    assert not any('bytes' in key for key in row)


def test_topology_metadata_distinguishes_detached_rank(monkeypatch):
    name='vllm.distributed.parallel_state'
    monkeypatch.setitem(sys.modules,name,NS(_DP=NS(ranks=[2,9])))
    assert audit._active_graph_world_ranks()==[2,9]
    monkeypatch.setitem(sys.modules,name,NS(_DP=None))
    assert audit._active_graph_world_ranks() is None
