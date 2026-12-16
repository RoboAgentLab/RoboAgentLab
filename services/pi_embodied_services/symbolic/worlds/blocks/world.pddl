; The world's true state and the operator's goal for the task in task.md.
(define (problem tower)
  (:domain blocks)
  (:objects red green blue yellow white - block)
  (:init (on red green) (ontable green) (clear red)
         (on blue yellow) (on yellow white) (ontable white) (clear blue)
         (handempty))
  (:goal (and (on red green) (on green blue) (on blue yellow) (ontable yellow) (ontable white) (clear white))))
