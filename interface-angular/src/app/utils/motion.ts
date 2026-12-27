/** The curves of src/styles/_tokens.scss, for animations that start from code. */
export const EASE_OUT = 'cubic-bezier(0.23, 1, 0.32, 1)';
export const EASE_IN_OUT = 'cubic-bezier(0.77, 0, 0.175, 1)';

/** The visitor's system asks for less motion. */
export function prefersStillness(): boolean {
  return matchMedia('(prefers-reduced-motion: reduce)').matches;
}

/** Smooth, unless the visitor's system asks for less motion. */
export function scrollBehavior(): ScrollBehavior {
  return prefersStillness() ? 'auto' : 'smooth';
}

/** CSS can tie an animation to the scroll position. See the mixin "scroll-linked" in src/styles/_mixins.scss. */
export function canFollowScroll(): boolean {
  return CSS.supports('animation-timeline: view()') && !prefersStillness();
}
