;; Blocks World Domain for Neuro-Symbolic Planning
;; Classic domain with colored blocks manipulation

(define (domain blocksworld)
  (:requirements :strips :typing)
  
  (:types 
    block - object
  )
  
  (:predicates
    ;; Block relationships
    (on ?x - block ?y - block)      ; block x is on block y
    (ontable ?x - block)             ; block x is on the table
    (clear ?x - block)               ; nothing is on top of block x
    
    ;; Gripper state
    (holding ?x - block)             ; robot is holding block x
    (handempty)                       ; robot gripper is empty
  )
  
  ;; Pick up a block from the table
  (:action pickup
    :parameters (?x - block)
    :precondition (and 
      (clear ?x) 
      (ontable ?x) 
      (handempty)
    )
    :effect (and 
      (holding ?x)
      (not (ontable ?x))
      (not (clear ?x))
      (not (handempty))
    )
  )
  
  ;; Put down a block onto the table
  (:action putdown
    :parameters (?x - block)
    :precondition (holding ?x)
    :effect (and 
      (ontable ?x)
      (clear ?x)
      (handempty)
      (not (holding ?x))
    )
  )
  
  ;; Stack a block onto another block
  (:action stack
    :parameters (?x - block ?y - block)
    :precondition (and 
      (holding ?x) 
      (clear ?y)
    )
    :effect (and 
      (on ?x ?y)
      (clear ?x)
      (handempty)
      (not (holding ?x))
      (not (clear ?y))
    )
  )
  
  ;; Unstack a block from another block
  (:action unstack
    :parameters (?x - block ?y - block)
    :precondition (and 
      (on ?x ?y) 
      (clear ?x) 
      (handempty)
    )
    :effect (and 
      (holding ?x)
      (clear ?y)
      (not (on ?x ?y))
      (not (clear ?x))
      (not (handempty))
    )
  )
)
