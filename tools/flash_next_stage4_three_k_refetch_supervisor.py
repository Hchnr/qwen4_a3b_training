"""Supervise the dedicated CPU 3K refetch audit with existing node guards."""
import json
from tools import flash_next_stage4_certificate_match_supervisor as base
from tools.flash_next_stage4_three_k_refetch_probe import CHECKS


class ThreeKProgress(base.MatchProgress):
    def feed(self,value,now):
        if type(value) is not dict or value.get('event') not in ('audit_started','audit_done','result'):
            return super().feed(value,now)
        stamp=value.get('stamp_ns')
        if type(stamp) is not int or stamp<1 or stamp/1e9>now+1 or stamp/1e9<self.started:
            raise ValueError('invalid event time')
        event_time=stamp/1e9
        if self.expired(event_time):raise ValueError('stage limit exceeded')
        event=value['event']
        if event=='audit_started' and set(value)=={'event','stamp_ns'} and self.phase=='match_done':
            self.phase='audit'
        elif event=='audit_done' and set(value)=={'event','stamp_ns','checks'} and self.phase=='audit':
            checks=value['checks']
            if type(checks) is not dict or set(checks)!=set(CHECKS) or any(x is not True for x in checks.values()):
                raise ValueError('incomplete audit')
            self.phase='audit_done'
        elif event=='result' and set(value)=={'event','stamp_ns','result'}:
            result=value['result']
            if (type(result) is not dict or set(result)!={'match','independent_certificate_valid'}
                    or result.get('match') not in ('matched','unknown')
                    or type(result.get('independent_certificate_valid')) is not bool
                    or (result['match']=='matched' and (self.phase!='audit_done' or self.completed!=8
                                                        or not result['independent_certificate_valid']))):
                raise ValueError('invalid audit result')
            self.result=result;self.phase='result'
        else:raise ValueError('out-of-order audit event')
        self.started=event_time

    def expired(self,now):
        if self.phase in ('audit','audit_done'):
            return now-self.started>300
        return super().expired(now)


def main():
    base.MatchProgress=ThreeKProgress
    base.PROBE_NAME='flash_next_stage4_three_k_refetch_probe.py'
    return base.main()

if __name__=='__main__':
    try:raise SystemExit(main())
    except Exception:
        print(json.dumps({'match':'unknown','independent_certificate_valid':False}),flush=True)
        raise SystemExit(1)
