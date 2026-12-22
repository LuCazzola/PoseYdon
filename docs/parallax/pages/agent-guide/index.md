# Agent Guide

**Hard rule: the code is the oracle, docs follow, and neither implies correctness.**
A claim here is a lead. Check it in the code before relying on it, and if the two
disagree, the page is what changes.

This section is operative: it holds what the code cannot tell you quickly.

| Page | Use it to... |
|---|---|
| [Map](map.md) | find where each piece of code lives. |
| [Recipes](recipes.md) | add something, one recipe per kind of thing. |
| [Generation contracts](generation.md) | change a process, model, sampler, control, operation, loss or conditioner. |
| [Testing](testing.md) | run the checks. |
| [Glossary](glossary.md) | look up a term or convention. |
| [Writing the User Guide](#user-guide-style) | write or redraw a User Guide page. |

## Keeping the docs true

Update docs in the same change as the code, and the map when files move. Point to code
rather than paraphrasing it: if reading the code would be as fast, the text should not
exist.

## Writing the User Guide {#user-guide-style}

How a User Guide page is written and drawn. The rules come from the round-trip page, reworked with
the owner. If a rule is wrong, fix it here.

The User Guide is for a person who wants a correct picture of the system. The person reads it
front to back, and must be able to see where the system differs from what they expected.

### The page

1. **Open with what and why.** The first sentence says what the subject is. The next sentences say
   which problem it solves. A page does not open with a sentence about the page itself.
2. **A flow starts with one block diagram.** A page that describes a path or a process opens with
   one diagram of the whole path, as wide as the text. Each box links to its section.
3. **Sections take the diagram apart, in its order.** Each section is one step of the story. Each
   section has its picture and its reasons. A `data-kicker` label on its `##` title names its role.
   Only a story, or a page too long for one picture, numbers its sections: `## 1) Title {#anchor}`.
   A story needs no label.
4. **Say what is lost by design.** When a process does not keep everything, a section lists what it
   gives up, and what checks the rest.
5. **End a story with a summary.** On a story page, a section "In short" tells the whole story again
   in a few lines: what the subject gives the reader, then one list item for each section, with a
   link to it. It uses the full width of the page, below the figure. The page writes no closing
   link: the "Next chapter" band shows the next page's `description`, the question that page
   answers. On a story page, a labelled divider starts the body ("Step by step") and the end
   ("Summary"), so the page reads as three parts: the overview, the body and the end.

### The sentences

6. **ASD-STE100.** One fact in each sentence, 20 words at most. Active voice, present tense. One word
   for one thing, from start to end. A paragraph has three sentences at most. Three or more parallel
   items are a list.
7. **Each sentence stands alone.** It does not lean on the sentence before it ("It must not").
   The cause comes first, then the example, then the consequence.
8. **Explain words in passing, never in a glossary.** A repository word stays when the sentence that
   first uses it explains it. Prefer the reader's word (character, top joint) and give the code name
   beside it, in code font. When names pile up, rephrase.
9. **Explain by examples.** The mechanism comes with examples that a reader can check against their
   own case ("Two examples: the floor, the facing"). A dataset, a file or a function only illustrates.
   It never carries the explanation.
10. **Each statement can be found wrong.** It names the value or the condition, and what follows from
    it: "A skeleton without its mesh is written as BVH only. Asked for FBX or GLB, the export stops
    with an error." A condition with many parts is a list, with every part.

### The pictures

11. **One colour, one meaning, in each picture.** A line under the picture says what each colour means.
12. **A picture is text that an agent edits.** It is a block of text in the Markdown: Mermaid, an SVG
    sketch, or a declarative block. Where a picture shows values the code holds (a chain of stages),
    it reads them from the config, so it cannot drift from the code.
13. **Say when a picture exaggerates.** "The picture shows the angle three times larger."
14. **A chain is drawn connected.** Its steps are joined by arrows. A step that can be undone shows
    both arrows: forward and back.
15. **Media come from a script.** A video or a render is made by a script in the repository, and the
    page names the script. Nothing is drawn by hand, so the docs check can tell when a clip is old.

### Interaction

16. **Interaction shows a comparison the reader would otherwise imagine.** A switch between real
    alternatives (the chains of two datasets), a slider between before and after, play and pause for
    motion. Nothing moves only for decoration.
17. **One figure follows the story.** On a long page, one figure stays in view and changes with the
    section read. The active section is the last one whose top has passed the centre of the figure.
    On a wide screen the figure sits beside the text, in the upper part of the screen. On a phone it
    sits above the text and takes about 40% of the screen.
18. **The page works on a phone.** The menu is a button. Controls are at least 40 px. Labels wrap and
    never overlap. A wide block of code scrolls inside its box.
19. **The page reads without its scripts.** Each interactive block shows its text form when its script
    does not run.
20. **Motion stops when the reader asks.** With reduced motion on, nothing plays by itself.

One part of rule 12 needs a component that parallax does not supply yet: a block that reads the
config. Until it exists, a block holds a copy of the config's values, and a change to the config
must change the block too. `parallax:sync` describes the components for the other rules.
