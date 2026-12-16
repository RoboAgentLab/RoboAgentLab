; A one-armed robot at a kitchen counter: items on surfaces and in a drawer.
(define (domain kitchen)
  (:requirements :strips :typing :negative-preconditions)
  (:types item place - object surface drawer - place)
  (:predicates (at ?i - item ?p - place) (holding ?i - item) (handempty)
               (open ?d - drawer) (fragile ?i - item))
  (:action pick
    :parameters (?i - item ?s - surface)
    :precondition (and (at ?i ?s) (handempty))
    :effect (and (not (at ?i ?s)) (not (handempty)) (holding ?i)))
  (:action take-out
    :parameters (?i - item ?d - drawer)
    :precondition (and (at ?i ?d) (open ?d) (handempty))
    :effect (and (not (at ?i ?d)) (not (handempty)) (holding ?i)))
  (:action place
    :parameters (?i - item ?s - surface)
    :precondition (holding ?i)
    :effect (and (not (holding ?i)) (handempty) (at ?i ?s)))
  (:action put-in
    :parameters (?i - item ?d - drawer)
    :precondition (and (holding ?i) (open ?d) (not (fragile ?i)))
    :effect (and (not (holding ?i)) (handempty) (at ?i ?d)))
  (:action open-drawer
    :parameters (?d - drawer)
    :precondition (and (handempty) (not (open ?d)))
    :effect (open ?d))
  (:action close-drawer
    :parameters (?d - drawer)
    :precondition (and (handempty) (open ?d))
    :effect (not (open ?d))))
