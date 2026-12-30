"""In-memory binding of an audited geometry plan to fresh source occurrences.

Research preparation only. Does not fetch tensors, run the model, admit
training, or prove distributed/privacy transport correctness.
"""
from collections import Counter
from dataclasses import dataclass
from tools.flash_next_stage4_certificate_match import PrivateCertificate, compare_captures
from tools.flash_next_stage4_fresh_plan import _validated_source, _dims
from tools.flash_next_stage4_three_k_certificate_verify import verify


@dataclass(frozen=True,repr=False)
class PrivateBinding:
    source_packs: tuple
    aprime: tuple
    b: tuple

    def __repr__(self):
        return '<private 3K research binding; training not admitted>'

    def __reduce__(self):
        raise RuntimeError('private binding cannot be serialized')

    __getstate__ = __reduce__


def bind_occurrences(captures,certificate,proof):
    if type(certificate) is not PrivateCertificate:
        raise ValueError('binding rejected')
    try:
        if compare_captures(captures,certificate)!='matched':
            raise ValueError('different geometry')
        return bind_fresh_occurrences(captures,node=0,proof=proof,expected_types=certificate.types)
    except Exception:
        raise ValueError('binding rejected') from None


def bind_fresh_occurrences(captures,*,node,proof,expected_types):
    """Bind a newly solved private geometry proof to fresh node occurrences."""
    from tools.flash_next_stage4_fresh_plan import FreshSourceCapture
    try:
        if (type(node) is not int or node not in (0,1) or type(captures) not in (tuple,list)
                or len(captures)!=8 or any(type(c) is not FreshSourceCapture for c in captures)):
            raise ValueError('invalid capture')
        ordered=sorted(captures,key=lambda c:c.rank)
        if ([c.rank for c in ordered]!=list(range(node*8,node*8+8))
                or any(len(c.records)!=4 for c in ordered)
                or any(c.source_fingerprints!=ordered[0].source_fingerprints for c in ordered)):
            raise ValueError('invalid source')
        verify(proof,expected_types)
        packs=tuple(pack for capture in ordered for pack in capture.records)
        _,samples=_validated_source(packs,node,1)
        by_geometry={}
        for ident in sorted(samples):
            by_geometry.setdefault(_dims(samples[ident]),[]).append(ident)
        table={}
        for index,(length,vision,count) in enumerate(expected_types):
            keys=by_geometry.pop((length,vision),None)
            if keys is None or len(keys)!=count:
                raise ValueError('geometry differs')
            for ordinal,key in enumerate(keys):
                table[(index,ordinal)]=key
        if by_geometry or len(table)!=len(samples):
            raise ValueError('incomplete binding')
        aprime=[]; b=[]
        for rank in proof['ranks']:
            a_rank=[]; b_rank=[]
            for two_segments in rank:
                left,right=(tuple(table[tuple(item)] for item in segment) for segment in two_segments)
                a_rank.extend((left,right));b_rank.append(left+right)
            aprime.append(tuple(a_rank));b.append(tuple(b_rank))
        expected=Counter({ident:1 for ident in samples})
        for variant in (aprime,b):
            if Counter(ident for rank in variant for pack in rank for ident in pack)!=expected:
                raise ValueError('occurrence coverage differs')
        if any(tuple(ident for pack in a for ident in pack)!=tuple(ident for pack in two for ident in pack)
               for a,two in zip(aprime,b,strict=True)):
            raise ValueError('rank order differs')
        return PrivateBinding(packs,tuple(aprime),tuple(b))
    except Exception:
        raise ValueError('binding rejected') from None
