"""Explicit reset-time curriculum, retaining the original profile for old runs."""
from copy import deepcopy


def curriculum_state(config, progress):
    course=config['curriculum']
    stages=course.get('stages')
    if stages:
        index=max(i for i,stage in enumerate(stages) if progress>=stage['start'])
        return dict(stage=index,**{k:deepcopy(stages[index][k]) for k in ['target_radius','max_obstacles','blocked_probability']})
    # Legacy semantics remain unchanged for reproducible old-checkpoint evaluation.
    near,far=course['near_target_radius'],course['far_target_radius']
    return dict(stage=-1,target_radius=[(1-progress)*a+progress*b for a,b in zip(near,far)],
                max_obstacles=1+min(4,int(4*progress)),
                blocked_probability=course['blocked_probability_final']*max(0,(progress-course['blocked_start'])/(1-course['blocked_start'])))
