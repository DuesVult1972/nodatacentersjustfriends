"""Split jobs (11-23): Scout splits a request, parts run at once, short summary on top."""
import threading, time, unittest

from mesh.jobs import JobBoard


class SplitJobTest(unittest.TestCase):
    def test_split_and_fallback(self):
        from mesh.jobs import JobBoard
        def light(msgs, mt, emit):
            if 'short summary' in msgs[-1]['content']:
                for t in 'SUMMARY': emit(t)
                return
            for t in '<think>x</think>["Part A?", "Part B?", "Part C?"]': emit(t)
        def heavy(msgs, mt, emit):
            q = msgs[-1]['content']
            txt = 'SUMMARY' if 'short summary' in q else 'ans:' + q.split('on its own: ')[-1]
            for ch in txt: emit(ch); time.sleep(0.01)
        b = JobBoard({'light': light, 'heavy': heavy}, {'light': threading.BoundedSemaphore(1), 'heavy': threading.BoundedSemaphore(2)},
                     {'light': lambda: (True, '', 'L'), 'heavy': lambda: (True, '', 'H')})
        j = b.submit_split([{'role': 'user', 'content': 'big request'}])
        for _ in range(200):
            r = b.get(j.id)
            if r['status'] in ('ready', 'failed'): break
            time.sleep(0.05)
        print(r['status']); print(r['text'])
        assert r['status'] == 'ready' and r['text'].startswith('**In short:** SUMMARY') and r['text'].count('### Part') == 3
        def light1(msgs, mt, emit): emit('["only one"]')
        b.runners['light'] = light1
        j2 = b.submit_split([{'role': 'user', 'content': 'tiny'}])
        for _ in range(200):
            r = b.get(j2.id)
            if r['status'] in ('ready', 'failed'): break
            time.sleep(0.05)
        print('fallback:', r['status'], r['text'][:30]); assert r['status'] == 'ready' and '###' not in r['text']



if __name__ == '__main__':
    unittest.main()
