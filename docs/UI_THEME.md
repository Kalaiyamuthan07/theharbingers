# Prometheus — UI Theme & Visual Language

> Companion to `PROJECT_DOCUMENTATION.md`. Defines the "Field Console" visual system for `web/`.
> Single source of truth alongside `web/src/styles/tokens.css`.

- **Direction:** Incident-command Field Console — flat technical surfaces, hairline 1px rules, corner ticks on live panels, uppercase micro-labels, diagonal hatch for unobserved cells, dotted texture for pending states, and one disciplined interrupt accent (`#F5B700`).
- **Neutrals:** `#10151B` console bg, `#171D24` panel, `#1F262E` raised panel, `#2A323B` hairline border, `#E8ECEF` primary text, `#8B96A1` secondary text, `#5B6670` caption text.
- **Interrupt accent:** `#F5B700` (primary action, active tab indicator, active scrubber).
- **Fire & terrain:** `#2E3A2E` unburned, `#FF4D1C` active fire, `#4A4A4A` burned, `#00C2D1` firebreak, `#3A4450` diagonal 45° hatch on `#171D24` for unobserved.
- **Risk tiers (paired with glyphs):** Low `#35C772`, Moderate `#F5B700`, High `#FF7A1A`, Extreme `#FF3B3B`.
- **Units:** Crew (circle `#3FD2C7`), Engine (thick-ring circle `#3FD2C7`), Helicopter (triangle `#5AA9FF`), Bulldozer (square `#F5B700`).
- **Fonts:** System sans & mono stacks only — zero external fonts or CDNs.
- **Print:** Pure black on white under `@media print`.
