"""Decorative, noninteractive effects selected by the current prediction."""


def sentiment_effect(label, *, paused=False):
    """Render a viewport overlay without scripts, network requests, or user text."""
    if label not in ("positive", "negative"):
        raise ValueError("A positive or negative prediction is required.")
    particles = []
    for index in range(60):
        positive = label == "positive"
        size = 18 + index % 12 if positive else 19 + index % 13
        duration = 8 + index % 8 if positive else 9 + index % 10
        content = '<span class="rs-leaf"></span>' if positive else ("❄", "❅", "❆")[index % 3]
        particles.append(
            f'<span class="rs-particle" style="left:{(index * 61.803) % 100:.2f}%;'
            f'font-size:{size}px;animation-duration:{duration}s;'
            f'animation-delay:-{((index * .61803) % 1) * duration:.3f}s">{content}</span>'
        )
    state = " rs-paused" if paused else ""
    return _STYLE + f'<div class="rs-atmosphere rs-{label}{state}" aria-hidden="true">' + "".join(particles) + "</div>"


_STYLE = """<style>
.rs-atmosphere{position:fixed;inset:0;overflow:hidden;pointer-events:none!important;z-index:99;opacity:.34;color:#efefeb}
.rs-atmosphere *{pointer-events:none!important}
.rs-atmosphere .rs-particle{position:absolute;top:-34px;font-family:Consolas,monospace;line-height:1;animation:rs-fall-soft 12s linear infinite;will-change:transform,opacity}
.rs-atmosphere.rs-positive .rs-particle{animation-name:rs-fall-turn}
.rs-atmosphere.rs-paused .rs-particle{animation-play-state:paused}
.rs-atmosphere .rs-leaf{display:block;width:1em;height:1.25em;background:#efefeb;clip-path:polygon(49% 0,59% 25%,74% 16%,72% 36%,96% 31%,84% 52%,100% 58%,65% 73%,56% 72%,55% 100%,48% 100%,48% 73%,36% 75%,0 59%,15% 52%,3% 31%,29% 37%,26% 16%,42% 26%);position:relative}
.rs-atmosphere .rs-leaf:after{content:'';position:absolute;inset:12% 22% 25%;background:linear-gradient(90deg,transparent 48%,#101010 49%,#101010 53%,transparent 54%),linear-gradient(38deg,transparent 48%,#101010 49%,#101010 52%,transparent 53%),linear-gradient(-38deg,transparent 48%,#101010 49%,#101010 52%,transparent 53%);opacity:.65}
@keyframes rs-fall-soft{
0%{transform:translate3d(0,0,0);opacity:0}
6%{opacity:1}
50%{transform:translate3d(14px,calc(50dvh + 17px),0) rotate(18deg)}
68%{opacity:1}
96%{opacity:0}
100%{transform:translate3d(-8px,calc(100dvh + 34px),0) rotate(35deg);opacity:0}
}
@keyframes rs-fall-turn{
0%{transform:translate3d(-16px,0,0) rotate(0deg);opacity:0}
6%{opacity:1}
25%{transform:translate3d(32px,calc(25dvh + 8.5px),0) rotate(85deg)}
50%{transform:translate3d(-24px,calc(50dvh + 17px),0) rotate(160deg)}
68%{opacity:1}
75%{transform:translate3d(32px,calc(75dvh + 25.5px),0) rotate(255deg)}
96%{opacity:0}
100%{transform:translate3d(0,calc(100dvh + 34px),0) rotate(340deg);opacity:0}
}
</style>"""
