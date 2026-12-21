; The world's true state and the operator's goal for the task in task.md. The facts are the ones
; refiners.py reads off state.json.
(define (problem obstruction)
  (:domain obstruction)
  (:objects a o1 o2 - block target side - region)
  (:init (on a side) (on o1 target) (on o2 target) (handempty))
  (:goal (and (on a target) (handempty))))
