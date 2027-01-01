# Security

What Foliotext does to protect accounts, keys and documents, and what it cannot do.

## Stored keys

- A key is encrypted as soon as it arrives. Only the caller program holds the private key that opens it.
- The account, connection, provider, address and sign-in method are sealed in with it. A stored value cannot be moved to another account or pointed at another server.
- It is never shown again. Every opening is recorded.
- Adding a connection, an API key or a computer needs the current password and sends an email.
- A password reset ends every session, and removes API keys and paired computers.
- Keys go only to the service they belong to. An address inside an answer is followed only on the same host.

## Documents and AI

| Risk | What happens |
|---|---|
| **Instructions hidden in a page** | There is no sure way to stop a model from following them, so it is given nothing to misuse: no tools, no browsing, no keys, one page at a time. |
| **Text a person cannot see** | It is compared with what is drawn, left out of every export and flagged. |
| **Invented or missing text** | Results from AI models are marked. A plain engine reads the same page when one is enabled, and differences are shown. Otherwise the page says it was not cross-checked. |
| **Harmful files** | PDFs and images are opened in a process of their own, with limits on time and memory. On Linux it has no network and sees no other files. |
| **Changed engines** | Packages have exact versions and fingerprints. Model files are fetched before any document is involved, then read offline, and refused if their fingerprint changes. |
| **Cost** | Each connection can have a monthly page limit. |

## Your own computer

- The program on your computer only calls out. Nothing can call in.
- You make the code on the website and type it on your computer. It works once, for ten minutes.
- The models it may use, and where they run, are set on your computer. The website cannot change them, and cannot send a question of its own.
- Its token is in a file locked to your account on that computer.

## Accounts and the website

- Passwords are stored with Argon2id and checked against known breaches. Only five characters of a fingerprint leave the server for that.
- Sessions are random tokens in a cookie that scripts cannot read. They end after 7 idle days.
- Another person's document, connection or computer answers 404, as if it did not exist.
- Changes are accepted only from the website's own address. Scripts run only with a code made for each page.
- Links that people type are checked when they are connected to, so a name cannot be pointed at an internal address afterwards.
- Logs hold no document text, file names, email addresses or keys.

## Payments

Off unless the operator gives a Paddle key. Card details are typed into Paddle's own form and never reach Foliotext. Only messages signed by Paddle change a plan. Paddle's script is allowed on the payment page and nowhere else.

## What this does not protect against

- **Someone who controls the server.** They can read documents, and catch keys as they are typed.
- **Someone who takes over the API program.** They cannot read stored keys, but could start readings with them, up to each limit.
- **Windows servers.** The limits on time and memory apply, but opened files can still reach the network. Engines that run code from their model files are refused there. Use Linux for documents from strangers.
- **The services you connect.** Each engine's page says what the company keeps and whether it trains on your pages.

## Reporting a problem

Open a private security advisory on the repository. Please do not use a public issue.
