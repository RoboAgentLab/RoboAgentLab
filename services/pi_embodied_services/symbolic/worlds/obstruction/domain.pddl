; Blocks on a table top seen from above, one hand. A block is on the target when it covers any part of
; it, and on the side otherwise. Whether a block fits where it is put is geometry, which the domain does
; not hold: refiners.py decides it on state.json (symbolic.tamp).
(define (domain obstruction)
  (:requirements :strips :typing)
  (:types block region)
  (:predicates (on ?b - block ?r - region) (holding ?b - block) (handempty))
  (:action pick
    :parameters (?b - block ?r - region)
    :precondition (and (on ?b ?r) (handempty))
    :effect (and (holding ?b) (not (on ?b ?r)) (not (handempty))))
  (:action place
    :parameters (?b - block ?r - region)
    :precondition (holding ?b)
    :effect (and (on ?b ?r) (handempty) (not (holding ?b)))))
