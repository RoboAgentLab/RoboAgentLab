; The world's true state and the operator's goal for the task in task.md.
(define (problem tidy)
  (:domain kitchen)
  (:objects apple knife cup spoon - item counter shelf sink - surface drawer - drawer)
  (:init (at apple counter) (at knife sink) (at cup counter) (at spoon drawer)
         (fragile cup) (handempty))
  (:goal (and (at apple drawer) (at knife drawer) (at spoon drawer) (at cup shelf) (not (open drawer)))))
