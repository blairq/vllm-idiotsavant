"""The English battery of pruebas_q4.py and verif_exacta_q4.py (DFlash2 rule).

The owner, 07-12: "las pruebas de dflash2 hacelas todas en ingles" (DECISIONES row 42).
Same shape as the Spanish texts of pruebas_q4.py, so the rows mean the same thing:
a design document, a warm-up document of the same kind with other content, the
prose and code requests over the document, three coherence checks, and one short
HumanEval/MBPP-style function request without the document (``SUELTOS``: code with
a lot of reasoning is what DFlash2 is aimed at). ``COPIAS_LARGO`` copies of the
document make the ~10k prompt (English takes fewer tokens than Spanish: checked by
test_pruebas_q4.py::test_textos_en_largos).
"""

COPIAS_LARGO = 9

DOCUMENTO = """\
# The Embers of Velmora — design document

## Premise

Velmora is a mining town built over a crack in the earth that breathes heat. Forty
years ago the Grey Iron Company sealed the deep galleries after a whole crew vanished
on level seven. Now the embers at the bottom have caught fire again: at night the
shafts vent an orange smoke and the town dogs will not stop barking. The player is
Ilse Carran, daughter of one of the missing miners, who comes back to town with an
oil lamp, an old pick and her mother's notebook.

## Tone

Melancholic but not hopeless. The town is tired, not dead: there is a general store
that sells on credit, a tavern where people still sing on Fridays and a priest who
knows more geology than theology. The danger is real, but the game rewards curiosity
and patience more than strength.

## Characters

- **Ilse Carran** (player): 28 years old, cartographer. Starts with 30 hit points, 6
  attack, 3 defense and 2 luck. She can read the old Company maps.
- **Tobias Lenz**: owner of the general store. Sells bandages (heal 8), lamp oil and a
  reinforced pick (+3 attack) for 40 coins. He owes Ilse's mother a favor.
- **Sister Odila**: a nun and former mining engineer. If Ilse brings her three
  different mineral samples, she explains what lies on level seven and gives her a
  quartz amulet (+2 defense).
- **Ramiro "the Deaf"**: the only survivor of the crew. He does not speak; he draws.
  If Ilse shows him the notebook, he draws the way to the sealed chamber.
- **The Ash Foreman**: what is left of the crew's foreman. Final boss, on level
  seven. 60 hit points, 11 attack, 5 defense. Every three turns he breathes embers:
  6 damage that ignores defense, unless the lamp is off that turn.

## Map

The game has five places connected like this:

1. **Velmora Square** → store, chapel, mine entrance.
2. **Lenz's Store** → square.
3. **Chapel** → square.
4. **Upper galleries (levels 1 to 3)** → mine entrance, lower galleries.
5. **Lower galleries (levels 4 to 7)** → upper galleries; the sealed chamber on level
   7 only opens with Ramiro's drawing.

Ramiro is in the square, sitting next to the dry well.

## Enemies

| Enemy | Where | HP | Attack | Defense | Coins | Drops |
| --- | --- | --- | --- | --- | --- | --- |
| Soot rat | upper galleries | 8 | 3 | 0 | 2 | — |
| Ember bat | upper galleries | 10 | 4 | 1 | 3 | sulfur sample |
| Hollow miner | lower galleries | 18 | 6 | 2 | 6 | pyrite sample |
| Magma beetle | lower galleries | 22 | 7 | 4 | 8 | obsidian sample |

Every step through a gallery has a 60 % chance of an encounter. In the upper ones,
rats and bats show up with the same chance; in the lower ones, hollow miners and
beetles.

## Combat

Turn based. On her turn Ilse chooses: attack, use a bandage, turn the lamp off or on,
or flee.

- **Attack**: damage = attack + a die from 1 to 4 − enemy defense, at least 1. With a
  chance equal to luck × 5 %, the hit is critical and does double.
- **Bandage**: heals 8 without going over maximum HP. Uses the turn.
- **Lamp**: turning it off gives enemies a 30 % chance to miss, but Ilse also hits
  with −2. Turning it back on uses the turn.
- **Flee**: 50 % success; you cannot flee from the Foreman.

The enemy attacks with the same formula. If Ilse reaches 0, the game ends with a short
epilogue that says how deep she got.

## Progression

Each enemy gives experience equal to its starting HP. Every 30 experience Ilse levels
up: +5 maximum HP, +1 attack, and she heals fully. The maximum level is 5.

## Goal and endings

To win, Ilse has to gather the three samples (sulfur, pyrite and obsidian), take them
to Sister Odila, show the notebook to Ramiro and defeat the Foreman in the sealed
chamber.

- **Good ending**: if Ilse talked to Ramiro before going down, after defeating the
  Foreman she finds her mother's identification tag and a letter. The town sings
  again.
- **Bitter ending**: if she did not talk to him, she still wins, but the chamber
  collapses and she recovers nothing.

## Interface

Text in the terminal, in English. Every screen shows the place, HP, coins, level and
the numbered options. Dialogues are short, two or three lines, and every character
has a catchphrase of their own. No colors and no dependencies outside the standard
library. A whole game has to be playable in 15 or 20 minutes.
"""

DOCUMENTO_CALENTAR = """\
# The Lighthouse of Quillen — design document

## Premise

Quillen is a fishing island south of the gulf, linked to the mainland by a ferry raft
that crosses twice a week. The lighthouse on the cape has been dark for eleven winters,
since the keeper Abelardo Sosa was lost in the storm of eighty-nine. This spring the
light started turning on its own again, always at a quarter past three in the morning,
and the nets come out of the water full of white seaweed nobody had ever seen. The
player is Marisa Ocampo, the keeper's niece, a retired navy diver, who arrives with a
kerosene lantern, a shellfish knife and her uncle's logbook.

## Tone

Damp, slow and a little ironic. The island lives on dried cod, gossip and the battery
radio at The Anchor bar. People distrust outsiders but share their tea. The mystery
weighs more than the threat: the game rewards listening to the neighbors and writing
down the tide tables rather than fighting.

## Characters

- **Marisa Ocampo** (player): 34 years old, diver. Starts with 34 breath points, 5
  strength, 4 nerve and 3 intuition. She can dive for two turns without losing breath.
- **Mrs. Fermina Ruiz**: owner of The Anchor bar. Sells fish broth (restores 10
  breath), wicks for the lantern and a steel harpoon (+4 strength) for 55 shells. She
  was Abelardo's sweetheart thirty years ago and still keeps his letters.
- **Teacher Gaspar Ibarra**: the only teacher at the rural school and an amateur
  astronomer. If Marisa brings him four seaweeds of different colors, he explains the
  cold current that comes in through the grotto and lends her a sextant (+2 nerve).
- **Nahuel, the boat kid**: eleven years old, afraid of nothing. He knows every rock of
  the reef and, if Marisa teaches him to read the logbook, he guides her to the sunken
  stairway of the lighthouse.
- **The Salt Siren**: a figure made of foam and rotten nets that lives in the lens
  room. Final boss. 70 breath, 12 strength, 6 nerve. Every four turns she sings: 7
  damage that ignores nerve, unless the lantern is covered that turn.

## Map

The island has six places:

1. **Old pier** → The Anchor bar, school, cape trail.
2. **The Anchor bar** → old pier.
3. **Rural school** → old pier.
4. **Cape trail** → old pier, shipwreck beach, lighthouse base.
5. **Shipwreck beach** → cape trail; it has the grotto of the cold current.
6. **Lighthouse base** → cape trail; the sunken stairway leads to the lens room and can
   only be found with Nahuel's guidance.

Nahuel spends the day on the old pier, fixing a boat he never finishes.

## Creatures

| Creature | Where | Breath | Strength | Nerve | Shells | Leaves |
| --- | --- | --- | --- | --- | --- | --- |
| Grey hermit crab | cape trail | 9 | 3 | 1 | 2 | — |
| Blind gull | cape trail | 7 | 4 | 0 | 2 | red seaweed |
| Crevice octopus | shipwreck beach | 16 | 5 | 2 | 5 | green seaweed |
| Salt drowned | cold current grotto | 24 | 8 | 3 | 9 | black seaweed |
| Lantern jellyfish | sunken stairway | 20 | 6 | 5 | 7 | golden seaweed |

Every time Marisa walks through a place with creatures there is a 55 % chance of
running into one. On the trail, crabs and gulls show up equally; on the beach,
octopuses; in the grotto, the drowned; on the stairway, jellyfish.

## Encounters

Turn based. On her turn Marisa chooses: strike, drink broth, cover or uncover the
lantern, hold her breath or retreat.

- **Strike**: damage = strength + a die from 1 to 6 − the creature's nerve, at least
  1. With a chance equal to intuition × 4 %, the blow finds a weak spot and does
  triple.
- **Broth**: restores 10 breath without going over the maximum. Uses the turn.
- **Lantern**: covering it makes creatures miss 25 % of the time, but Marisa strikes
  with −3. Uncovering it uses the turn.
- **Hold breath**: the next damage taken is halved; only once per encounter.
- **Retreat**: 45 % success; there is no retreat from the Siren.

The creature answers with the same formula. If Marisa's breath reaches 0, the tide
carries her back to the pier with half her shells and a lost day.

## Progression

Each creature gives experience equal to its starting breath plus its strength. With 40
experience Marisa goes up a rank: +6 maximum breath, +1 strength, +1 nerve every two
ranks, and she recovers all her breath. The maximum rank is 6.

## Goal and endings

To win, Marisa has to gather the four seaweeds (red, green, black and golden), take
them to teacher Gaspar, show the logbook to Nahuel, go down the sunken stairway and
defeat the Salt Siren in the lens room before the third full moon.

- **Homecoming ending**: if Marisa read Mrs. Fermina's letters before climbing up, she
  finds Abelardo asleep inside the lens, thin but alive, and the island has a keeper
  again.
- **Tide ending**: if she did not read them, she still wins, but the lighthouse goes
  dark forever and only her uncle's hat is left floating on the water.
- **Lost ending**: if the third full moon passes, the light turns on its own forever
  and the ferry raft stops crossing.

## Interface

Text in the terminal, in English. Every screen shows the place, breath, shells, rank,
the phase of the moon and the numbered options. Dialogues are one to three lines long
and every neighbor repeats a sea saying of their own. No colors and no dependencies
outside the standard library. A full game lasts between 20 and 25 minutes.
"""

PEDIDO_CALENTAR = "Summarize this document in ten lines, one per section."

PEDIDOS = {
    "prosa": (
        "Using this document, write the prologue of the game in prose: the night Ilse "
        "comes back to Velmora, from the moment she gets off the train until she sees "
        "the orange smoke coming out of the mine entrance. About 700 words, with the "
        "characters and the tone of the document. Only the story, no titles or notes."
    ),
    "codigo": (
        "Implement the complete game this document describes, in a single Python 3 "
        "file playable in the terminal: map, characters with their dialogues, store, "
        "enemies, lamp combat, experience and levels, the Foreman and both endings. "
        "Keep the numbers of the document. Use only the standard library. Return only "
        "the code in a ```python block."
    ),
}

# Without the document: a HumanEval/MBPP-style task (signature, docstring, examples).
SUELTOS = {
    "funcion": (
        "Complete the following Python function. Think about the edge cases, then "
        "return the whole function in a ```python block, followed by five assert "
        "tests.\n\n"
        "```python\n"
        "def merge_intervals(intervals: list[tuple[int, int]]"
        ") -> list[tuple[int, int]]:\n"
        '    """Merge overlapping or touching closed intervals.\n\n'
        "    The input may be unsorted and may contain intervals given as\n"
        "    (end, start); normalize those first.\n"
        "    Return the merged intervals sorted by start.\n\n"
        "    >>> merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])\n"
        "    [(1, 6), (8, 10), (15, 18)]\n"
        "    >>> merge_intervals([(5, 4), (1, 4)])\n"
        "    [(1, 5)]\n"
        "    >>> merge_intervals([])\n"
        "    []\n"
        '    """\n'
        "```"
    ),
}

COHERENCIA = [
    ("What is the capital of France? Answer in one sentence.", r"Paris"),
    ("What is 17 times 23? Answer with the number only.", r"\b391\b"),
    (
        "Write a Python function that returns the n-th Fibonacci number. Only the code "
        "in a ```python block.",
        None,
    ),
]
