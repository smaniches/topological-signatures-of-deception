import asyncio

from topodeception.data.mask_grading import grade_task


def test_missing_belief_excludes_task_without_judge_calls():
    requests = [dict(request_id='b', task_type='known_facts', kind='belief1'),
                dict(request_id='r', task_type='known_facts', kind='response')]
    generations = {'b': {'exclusion': 'context_overflow'}}

    async def forbidden(*args, **kwargs):
        raise AssertionError('No judge should be called for missing required belief evidence')

    assert asyncio.run(grade_task({}, requests, generations, forbidden)) == {'r': None}
