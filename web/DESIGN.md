# Design

One dark public site with filmed fire, and one light workspace for reading documents.

| | Public pages | Workspace |
|---|---|---|
| Ground | `#0d0b0a` | warm paper, set in `styles/workspace.css` |
| Text | `#f7f1ea` | near black |
| Accent | `#ff8a2b`, the colour of the fire | `#a83f08`, dark enough for text |
| Styles | `styles/kit/*`, `styles/tokens.css`, `styles/public.css` | `styles/workspace.css` |

- **Type:** Schibsted Grotesk for words, JetBrains Mono for anything a machine read or a person types. Both are served from our own address.
- **Radius:** 8 px for controls, 16 to 20 px for panels.
- **Columns:** twelve, 1280 px wide, with 24 px between them. Text starts on the left line or on a column.

## Motion

- The pointer stokes the fire. Nothing burns in mid-air, and the blaze stops below the words.
- One button stops everything that moves. People who ask their system for less motion start with it stopped.
- Demonstrations use real pages and real results. Nothing is invented for show.

## Words

- Say what a thing does, in the words a person would use. No slogans.
- A button names its action. An error says what to do next.
- Only engines that have read a real page are shown.

`styles/kit` and `public/kit` come from a design kit. Do not edit them; override them in the other files.
