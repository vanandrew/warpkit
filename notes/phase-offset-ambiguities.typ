#set document(
  title: "Phase offset ambiguities in multi-echo field mapping",
  author: "Andrew Van",
)
#set page(
  paper: "us-letter",
  margin: (x: 1.1in, y: 1in),
  numbering: "1",
)
#set text(font: ("New Computer Modern", "Times New Roman"), size: 10.5pt)
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")
#show heading.where(level: 1): it => block(above: 1.4em, below: 0.8em)[
  #set text(size: 13pt, weight: "bold")
  #it
]
#show heading.where(level: 2): it => block(above: 1.1em, below: 0.6em)[
  #set text(size: 11pt, weight: "bold")
  #it
]
#show raw.where(block: false): it => box(
  fill: luma(240), inset: (x: 3pt, y: 0pt), outset: (y: 3pt), radius: 2pt, it,
)

#let dte = $Delta "TE"$
#let phiuw = $Delta phi_"uw"$

// `breakable: false` for short boxes that must not split across a page; the
// long specification box in section 8 is taller than a page and has to break.
#let defn(body, breakable: true) = block(
  width: 100%, stroke: 0.5pt + luma(160), inset: 9pt, radius: 2pt,
  breakable: breakable, body,
)
#let proof(body) = block(inset: (left: 12pt), text(size: 10pt, body))

#align(center)[
  #text(size: 17pt, weight: "bold")[
    Phase offset ambiguities in multi-echo field mapping
  ]
  #v(0.9em)
  #text(size: 10.5pt)[Andrew Van]
  #v(0.15em)
  #text(size: 9.5pt)[July 28, 2026]
]

#v(1em)

#outline(indent: auto, depth: 2)

#v(1.2em)

= Introduction

In multi-echo field mapping, the field is estimated from how fast phase
accumulates from one echo to the next. The phase in each voxel also contains a
contribution that has nothing to do with the field. This is an offset from the
receive coils, which is already present at zero echo time and is the same at every
echo. It depends on the geometry of the coils and varies rapidly in space: it is
steep near the coil elements and jumps between receive channels, so the measured
phase can be rough even where the field is smooth. Spatial unwrapping assumes that
neighbouring voxels differ by less than half a turn, and raw phase breaks that
assumption. The offset is therefore estimated and removed before anything else is
done.

The offset cannot be measured directly. It has to be inferred from the same wrapped
phase that it corrupts, and the inference leaves one integer undetermined, a whole
number of turns shared by the entire image. If that integer is wrong, the field
is wrong by the same large amount everywhere. This note explains where the integer
comes from, which rule is normally used to choose it, why the rule sometimes fails
on individual frames, and how MEDIC repairs those frames.

= Phase offset estimation

The symbols used throughout are collected here for reference. Each is introduced
again where it first appears.

#defn[
*Notation.* A quantity is *wrapped* when it is confined to $(-pi, pi]$.

#table(
  columns: (auto, auto, 1fr),
  stroke: none,
  inset: (x: 4pt, y: 2.5pt),
  [$theta$, $f$],   [],           [true coil offset (rad) and field offset (Hz)],
  [$phi_e$],        [wrapped],    [recorded phase at echo $e$],
  [$Delta phi$],    [wrapped],    [phase difference $W(phi_1 - phi_0)$],
  [#phiuw],         [unwrapped],  [the same difference after spatial unwrapping],
  [$k$],            [],           [the ratio $"TE"_0 slash #dte$],
  [$N$],            [integer],    [index of a candidate; $N = 0$ is what the unwrapper returned],
  [$N^*$],          [integer],    [index of the correct candidate; not observable],
  [$hat(theta)_N$, $hat(f)_N$], [], [offset (wrapped) and field of candidate $N$],
  [$M$],            [integer],    [index of the candidate whose field the second unwrapping returned],
  [$psi_e$],        [neither],    [recorded phase minus an estimated offset],
  [$tilde(f)_N$],   [],           [field fitted to $psi_e$ after removing $hat(theta)_N$],
)

*Units.* Echo times are in seconds, so a phase slope divided by $2 pi$ is a
frequency in Hz.
]

== Signal model

Suppose $E$ echoes are acquired at times $t_0 < t_1 < ... < t_(E-1)$. The field adds
phase in proportion to time, so before wrapping the phase at echo $e$ is
$theta + 2 pi f t_e$. The scanner records only the wrapped value. Writing the
wrapping operation as $W(x) = arg(e^(i x))$, the recorded phase is

$
  phi_e = W(theta + 2 pi f t_e).
$ <eq:model>

If the phase were not wrapped, two echoes would be enough to find $theta$ and $f$ by
fitting a straight line. Because it is wrapped, each point on that line is known
only up to a multiple of $2 pi$, and infinitely many pairs $(theta, f)$ fit the data.

We will need two properties of $W$. The first is that whole turns do not affect it:
$W(x + 2 pi m) = W(x)$ for any integer $m$. Every real $x$ can therefore be written
in exactly one way as $x = W(x) + 2 pi m$. Wrapping throws $m$ away, and unwrapping
tries to get it back. The second concerns differences. Subtracting two wrapped
values does not in general give a wrapped result, because $W(x) - W(y)$ can lie
anywhere in $(-2 pi, 2 pi)$. Wrapping once more corrects this:

$
  W(W(x) - W(y)) = W(x - y).
$ <eq:diffid>

== Echo spacing

An echo-planar train produces echoes at a constant spacing,

$
  t_e = "TE"_0 + e dot #dte, quad e = 0, 1, ..., E-1,
$ <eq:spacing>

where $"TE"_0$ is the first echo time and #dte is the spacing. The spacing alone sets
two field scales that appear throughout this note. The *wrap spacing*
$1 slash #dte$ is the field that adds exactly one extra turn between neighbouring
echoes, and we will see that it is also the distance between neighbouring solutions
for the field. The *half-wrap* $1 slash (2 #dte)$ is half of that. It is the point
midway between a solution at zero field and its neighbour, so it is the decision
boundary for any rule that prefers the smallest field. In the dataset used as a
reference in @sec:data, #dte is $24.73$ ms, which gives a wrap spacing of about
$40.4$ Hz and a half-wrap of about $20.2$ Hz.

== Recovering the offset

The offset is estimated with a method called MCPC-3D-S. It relies on the fact that
$theta$ is the same at every echo and so cancels when one echo is subtracted from
another. For the first two echoes,

$
  Delta phi = W(phi_1 - phi_0)
  = W((theta + 2 pi f t_1) - (theta + 2 pi f t_0))
  = W(2 pi f #dte).
$

The second equality is @eq:diffid applied to the two recorded phases, which is also
why the outer $W$ is needed.

What remains depends only on the field. It is still wrapped, but it varies slowly in
space, so a region-growing algorithm can restore the missing turns. Such an
algorithm works by comparing neighbouring voxels. It can recover how many turns
separate one voxel from another, but not how many turns the image as a whole is away
from the truth. Its result, which we write #phiuw, may therefore differ from the true
unwrapped difference by a whole number of turns.

Given #phiuw, the offset follows by extrapolating the first echo back to $t = 0$. The
phase gained between $t = 0$ and the first echo is $k$ times the phase gained over
one echo spacing, where $k = "TE"_0 slash #dte$, so

$
  hat(theta) = W(phi_0 - k dot #phiuw).
$ <eq:est>

The outer $W$ brings the result back into $(-pi, pi]$, since #phiuw can be
arbitrarily large. Everything in @eq:est is now known except the whole number of
turns that may be missing from #phiuw.

= The candidate solutions

Since the missing number of turns is unknown, we consider every value it could take.
Adding $N$ turns to what the unwrapper (ROMEO) returned gives

$
  #phiuw^((N)) = #phiuw + 2 pi N, quad N in ZZ,
$ <eq:shift>

with $N = 0$ standing for the unwrapper's own result. Each choice of $N$ fixes both an
offset and a field, and we call that pair a *candidate*. Its offset comes from
substituting @eq:shift into @eq:est, where the added turns are multiplied by $k$:

$
  hat(theta)_N = W(phi_0 - k(#phiuw + 2 pi N)) = W(hat(theta)_0 - 2 pi k N).
$ <eq:offn>

Its field is the phase gained over one echo spacing, converted to a frequency:

$
  hat(f)_N = (#phiuw^((N))) / (2 pi #dte) = hat(f)_0 + N / (#dte).
$ <eq:fldn>

One of the candidates is correct. Call its index $N^*$, so that
$hat(theta)_(N^*) equiv theta$ and $hat(f)_(N^*) = f$. The whole difficulty is that
nothing we can observe tells us which one it is.

Two features of these equations matter later. First, a single integer controls both
quantities. Moving from one candidate to the next changes the field by
$1 slash #dte$ and the offset by $2 pi k$ at the same time, so no candidate combines
the correct field with a wrong offset, or the reverse. Second, the candidates are
isolated values with nothing in between. Choosing the wrong one makes the field
wrong by at least a full wrap, never by a little.

== The rule ROMEO applies <sec:rule>

Something has to choose between the candidates, and in ROMEO this is done by a step
called global correction. After unwrapping in space, ROMEO rounds the phase in each
voxel to the nearest whole number of turns, takes the median of those numbers over
the mask, and subtracts that many turns from the entire image. Afterwards the median
is zero:

$
  "median" round(#phiuw slash 2 pi) = 0.
$ <eq:cg>

This is really a condition on the field. By @eq:fldn, one turn of the phase
difference corresponds to a field of $1 slash #dte$, so a turn count that rounds to
zero means that

$
  abs(hat(f)_0) < 1 / (2 #dte).
$ <eq:half>

In words, the field must lie within the half-wrap. Neighbouring candidates are a full
wrap apart, so only one of them can satisfy this, and it is the one whose field is
closest to zero. Here $hat(f)_0$ stands for a single field value that summarises the
whole image. ROMEO's summary is an unweighted median of rounded turn counts over its
own mask, and @sec:field discusses whether that is the best one to use.

@eq:half is an assumption, not a measurement. The reason to believe it is physical:
before imaging, the scanner tunes its demodulation frequency to the centre of the
water resonance, so the field that remains should be small. When that holds, the rule
returns the correct candidate. When it does not, the rule returns a neighbouring one,
and nothing in the data shows that this has happened. The following result makes that
precise.

#defn[
*Proposition 1.* For evenly spaced echoes, every candidate predicts the same
recorded phase. That is, $W(hat(theta)_N + 2 pi hat(f)_N t_e)$ does not depend on
$N$, at any echo.
] <prop:alias>

No statistic computed from the phase can therefore rank one candidate above another,
and some outside assumption such as the one in @eq:half is unavoidable. The proof is in
#link(<app:alias>)[Appendix A], together with a picture of the candidates and a
discussion of what the result does not cover.

= Why the rule fails on some frames <sec:fail>

Choosing the wrong candidate would do little harm if the same wrong choice were made
for the whole acquisition. Every frame would be displaced by the same multiple of
$1 slash #dte$. The field is measured relative to an arbitrary demodulation frequency
in any case, so a constant added to all frames changes neither the temporal contrast
nor the spatial structure.

The trouble is that the choice is made again for every frame. A functional
acquisition is processed frame by frame, and each frame applies @eq:cg to its own
data without looking at its neighbours. The median in @eq:cg varies a little from
frame to frame, because it reflects physiological change, subject motion, and noise in
the voxels that the mask lets in. It is then compared with a fixed boundary. If the
field is far below the half-wrap, these variations are too small to matter and every
frame gets the same answer. If the field is close to the half-wrap, a small variation
is enough to push some frames over the boundary.

For a subject whose field lies near the half-wrap, ROMEO's global correction is
therefore occasionally wrong by one turn. Because the candidates are a full wrap
apart, a frame on the wrong side of the boundary is displaced by $1 slash #dte$, not
by a small amount. The resulting time series is stable to a fraction of a hertz on
most frames and jumps by a full wrap on a scattered few, with no values in between.
This is what does the damage: a field that switches between two values within one
acquisition corrupts the very temporal structure that the acquisition was meant to
measure.

= Detecting a mismatched offset and field <sec:detect>

#link(<prop:alias>)[Proposition 1] rules out any test that ranks one candidate
against another, so no test can tell us that ROMEO chose the wrong one. A more modest
test is still possible. It asks whether the offset and field that the pipeline has
produced belong to the same candidate at all.

They might not, because they come from two separate steps. The first step uses #phiuw
to compute the offset, following @eq:offn. The second step removes that offset from
every echo and unwraps again to obtain the field. It unwraps the first echo in space,
which applies the rule in @eq:cg a second time, and then unwraps each later echo
against the one before it. The second step is not told which candidate the first one
chose.

== When the two agree

Suppose the offset $hat(theta)_N$ has been removed. By
#link(<prop:alias>)[Proposition 1], what remains is the phase of the field $hat(f)_N$
with no offset, whether or not $N$ is the correct candidate. At the first echo this
phase amounts to $hat(f)_N "TE"_0$ turns. The rule in @eq:cg leaves it alone if that
number rounds to zero over the bulk of the image, which means that

$
  abs(hat(f)_N) < 1 / (2 "TE"_0).
$ <eq:window>

If this holds, the later echoes are unwrapped correctly against the first, and the
field returned is $hat(f)_N$. The offset and field match. If it does not hold, the rule
removes whole turns from the first echo that should have stayed, and the later echoes
are unwrapped against a first echo that is wrong by those turns. When $"TE"_0$ is
shorter than #dte, as in the reference data of @sec:data, the field returned then
belongs to a different candidate from the offset.

The boundary in @eq:window is not the half-wrap. It depends on the first echo time
instead of the echo spacing, and it is the wider of the two when $"TE"_0 < #dte$: about
$35.2$ Hz in the reference data, against a half-wrap of $20.2$ Hz. This decides what the
test can see. On a frame where ROMEO chose wrongly, the correct field lies just beyond
the half-wrap, and the wrong choice lies about as far from zero on the other side. Both
satisfy @eq:window, so both give a matched offset and field. The test therefore does
not detect ROMEO's wrong choice. What it detects are choices of $N$ that lie further
out.

== The trace left by a mismatch

Removing an offset $hat(theta)_N$ from the recorded phase leaves

$
  psi_e = phi_e - hat(theta)_N.
$

This is a difference of two wrapped values, so it is not confined to one turn. We
unwrap it as described above and fit a straight line,

$
  psi_e approx c + s dot t_e.
$ <eq:fit>

The slope $s$ gives the field, $tilde(f)_N = s slash 2 pi$. The intercept $c$ is the
phase that the line predicts at $t = 0$, and this is where a mismatch shows. If the
offset and the field belong together, removing the offset leaves only phase
due to the field, which is zero at $t = 0$, so the line passes through the origin. If
they do not belong together, the line misses the origin by an amount that depends on
how many candidates apart they are.

#defn[
*Proposition 2.* Let the offset removed be $hat(theta)_N$, and let the field returned
by the second unwrapping be $hat(f)_M$. Then
$
  psi_e equiv 2 pi hat(f)_M t_e + c mod 2 pi,
  quad quad c = W(2 pi k (N - M)),
$
with $c$ identical at every echo.
] <prop:offset>

#proof[
*Proof.* By #link(<prop:alias>)[Proposition 1], candidate $M$ reproduces the recorded
phase, so $phi_e equiv hat(theta)_M + 2 pi hat(f)_M t_e$. By @eq:offn,
$hat(theta)_N equiv hat(theta)_M - 2 pi k (N - M)$. Subtracting gives
$psi_e equiv 2 pi hat(f)_M t_e + 2 pi k (N - M)$, and the constant does not depend on
$e$. #h(1fr) $qed$
]

Two things make this intercept easy to use. It is the same at every echo, so it moves
the whole fitted line instead of averaging out. It is also the same in every voxel, so
it can be estimated by pooling a large mask without being diluted.

== What the intercept can and cannot settle

The intercept does not say whether the offset is right, or whether the field is right.
It says only whether the two agree with each other, which is the one property that the
data can check. It can therefore eliminate choices of $N$ but cannot rank the ones that
remain. A choice with a large intercept has paired an offset with a field that does
not match it, and can be discarded. Choices with $c approx 0$ are all genuine
candidates, they predict identical data by #link(<prop:alias>)[Proposition 1], and
choosing between them still requires the assumption in @eq:half.

A real frame shows how the two divide the work. @tab:frame gives the result of each
choice on frame 44 of sub-20828 in the reference data, a frame on which ROMEO chose
wrongly. The fields are weighted medians over the brain, as described in @sec:field.

#figure(
  table(
    columns: 5,
    stroke: none,
    align: (center, center, center, center, left),
    inset: (x: 8pt, y: 3pt),
    table.hline(stroke: 0.5pt),
    table.header([$N$], [$hat(f)_N$ (Hz)], [$tilde(f)_N$ (Hz)], [$abs(c)$ (rad)], [Outcome]),
    table.hline(stroke: 0.5pt),
    [$-1$], [$-63.28$], [$17.60$],  [$0.93$], [eliminated: offset and field do not match],
    [$0$],  [$-22.84$], [$-22.84$], [$0.00$], [survives; ROMEO's choice],
    [$+1$], [$17.60$],  [$17.60$],  [$0.00$], [survives; smallest field, so selected],
    table.hline(stroke: 0.5pt),
  ),
  caption: [
    The three choices of $N$ on a frame where ROMEO chose wrongly. $hat(f)_N$ is the
    field that belongs to the offset removed, and $tilde(f)_N$ is the field that the
    second unwrapping returned.
  ],
) <tab:frame>

The intercept does not repair this frame. ROMEO's choice, $N = 0$, fits the data as well
as $N = +1$ does. The repair comes from the assumption: of the two survivors, $N = +1$
has the smaller field, and a more careful measurement of the field than ROMEO's is
enough to show it.

The elimination is needed for a different reason. The choice $N = -1$ returns the same
field as $N = +1$, $17.60$ Hz, so the assumption alone could not tell them apart. Its
offset, however, belongs to a field of $-63.28$ Hz. That offset is what would later be
removed from every echo, and the error would spread to everything downstream.

= The selection algorithm

The procedure runs once per frame and returns the number of turns $N$ to add to
#phiuw.

#defn[
*Step 1: list the choices.* Consider $N in {-1, 0, +1}$. Each step is a full wrap of
global field, and @eq:cg has already brought the field inside the half-wrap, so a
correction of more than one wrap cannot arise.

*Step 2: measure the intercepts.* For each $N$, compute $hat(theta)_N$ from @eq:offn,
remove it from both echoes, unwrap again, and fit the line in @eq:fit. Record $abs(c)$,
reduced to one number over a conservative brain mask.

*Step 3: eliminate.* Discard every choice whose $abs(c)$ exceeds a cutoff. A matched
offset and field give an intercept of $0$. By #link(<prop:offset>)[Proposition 2], a
mismatch of one candidate gives $abs(W(2 pi k))$, a mismatch of two gives
$abs(W(4 pi k))$, and so on. The cutoff is half of $abs(W(2 pi k))$ or half of the
largest intercept observed, whichever is smaller. The observed value is needed because a
mismatch of two can leave a smaller intercept than a mismatch of one.

*Step 4: select.* If one choice survives, take it, whatever its field. If none
survives, change nothing, because a failed fit is not evidence for any choice. If
several survive, the data cannot separate them, so apply @eq:half and take the one
with the smallest $abs(tilde(f)_N)$, the field that the fit actually returned.
]

Step 3 relies on evidence and step 4 on an assumption, and their order matters. The
assumption is consulted only for choices that the data has already accepted, so it can
never override the data.

Step 4 is what repairs a frame on which ROMEO chose wrongly, because the wrong choice
and the correct one both survive step 3 when $"TE"_0 < #dte$ (@sec:detect). It applies the same condition that ROMEO
applied in the first place, so it is fair to ask what has been gained. The answer is a better measurement of the field. ROMEO
uses an unweighted median of rounded turn counts over a dilated mask. Rounding
discards the information about how close the decision was, and dilating the mask lets
in edge voxels, whose fields are extreme. Step 4 uses the field itself, weighted, over
a conservative mask. @sec:field explains why this matters.

There is one special case. If $k$ is a whole number, then $W(2 pi k (N - M)) = 0$ for
every $N$ and $M$, and the intercept carries no information. By @eq:offn, however, the offset
is then the same for every $N$ as well. The choice has no effect on the output, and
$N = 0$ is as good as any other. An implementation can test for this case explicitly.
If it does not, it still returns $N = 0$: in floating point, $W(2 pi k)$ comes
out near $10^(-16)$ instead of zero, which makes the cutoff so small that every choice
is discarded, and step 4 then changes nothing.

= Estimating the field <sec:field>

Step 4 is only as reliable as the field estimate it uses. That estimate has to measure
the right thing, and it has to be steady from frame to frame.

The right thing to measure is the field in *bulk tissue*, because that is what the
scanner centres when it adjusts its frequency. The assumption in @eq:half concerns
that field. It says nothing about the mean field, or about the median over whatever mask
happens to be available.

The distribution of field values in bulk tissue is broad and skewed to the right, with
long tails from air-tissue interfaces, sinuses and the edges of the mask. The half-wrap
boundary falls within the body of this distribution, not out in a tail. A mean or an
M-estimator is pulled by the tails, which brings it systematically closer to the
boundary without describing bulk tissue any better. A median is much less affected, so
MEDIC uses a median.

Two further choices reduce the influence of the tails. The median is taken over an
eroded brain mask, which removes voxels at the edge. It is also weighted by squared
magnitude, which reduces the influence of low-signal voxels, since these are
over-represented in the tails. The magnitude comes from the second echo. The field is
computed from the difference between two echoes, and the noise in that difference is
dominated by the weaker one.

= The algorithm in full

This section restates the algorithm as a specification. All quantities are per voxel
unless a median over a mask is written explicitly, and the whole procedure is applied
to each frame independently.

#defn[
*Input.* Magnitudes $m_0, m_1$ and wrapped phases $phi_0, phi_1$ at the first two
echo times $"TE"_0$ and $"TE"_1$; an unwrapping mask $Omega$; a conservative mask
$Omega_"c" subset.eq Omega$ for the medians.

*Output.* The phase offset $hat(theta)$.

*Constants.* $#dte = "TE"_1 - "TE"_0$, $quad k = "TE"_0 slash #dte$, $quad
delta = abs(W(2 pi k))$.

#v(0.5em)
*1. Unwrap the phase difference.*
$
  S = m_0 m_1 e^(i (phi_1 - phi_0)),
  quad
  Delta phi = arg S,
  quad
  #phiuw = "ROMEO"(Delta phi; abs(S), Omega).
$
ROMEO returns a spatially unwrapped image that satisfies @eq:cg.

*2. Reconstruct each choice.* For $N in {-1, 0, +1}$:
$
  hat(theta)_N &= W(phi_0 - k (#phiuw + 2 pi N)), \
  (psi_0^((N)), psi_1^((N))) &= "ROMEO"_"4D" ((phi_0, phi_1) - hat(theta)_N;
    (m_0, m_1), Omega, ("TE"_0, "TE"_1)), \
  s^((N)) &= (psi_1^((N)) - psi_0^((N))) slash #dte,
  quad quad
  tilde(f)_N = s^((N)) slash 2 pi, \
  c_N &= abs(op("med")_(Omega_"c") [psi_0^((N)) - s^((N)) "TE"_0]).
$
$"ROMEO"_"4D"$ applies @eq:cg a second time, to the first echo. This is why
$tilde(f)_N$ need not equal the candidate's field $hat(f)_N$ from @eq:fldn, and so why
$c_N$ can be nonzero. The two can differ when $hat(f)_N$ does not satisfy @eq:window.

*3. Set the cutoff and eliminate.*
$
  sigma = min(max_N c_N, delta),
  quad quad
  cal(C) = {N : c_N < sigma slash 2}.
$
If $delta$ is zero, return $hat(theta)_0$. In that case $k$ is a whole number, so by
@eq:offn the offset does not depend on $N$. Test for this within a tolerance, since
$W(2 pi k)$ evaluates to a small rounding error in floating point and not to exactly
zero.

*4. Select.*
$
  hat(N) = cases(
    0 & "if" cal(C) = nothing,
    N & "if" cal(C) = {N},
    display(op("arg min")_(N in cal(C)) abs(op("med")_(Omega_"c")^(w) tilde(f)_N))
      & "otherwise," quad w = m_1^2.
  )
$

*5. Return* $hat(theta)_(hat(N))$.
]

Three details are easy to get wrong when implementing this. First, the two medians are
different on purpose. Step 2 uses a plain median because it estimates a single global
constant. Step 4 uses a median weighted by $m_1^2$ because it summarises a skewed
distribution, as described in @sec:field. Second, $sigma$ in step 3 is the smaller of
$delta$, the intercept left by a mismatch of one candidate, and the largest intercept
observed. Using $delta$ alone is not enough. In the reference data $delta slash 2$ is
$1.34$ rad, and the mismatched choice in @tab:frame has an intercept of only $0.93$ rad,
so it would survive. Third,
the cases in step 4 must be checked in order. An empty $cal(C)$ returns $0$ without
consulting @eq:half, a single survivor is taken whatever its field, and only a tie is
decided by @eq:half.

== What the components must provide

The specification does not say how to build the spatial unwrapper, the two masks or
the weighted median. Any version will do if it has the following properties.

*The unwrapper* must impose @eq:cg on what it returns. In step 1 this applies to the
phase difference, and in step 2 to the echo that is unwrapped first. The selection
reads nothing but the returned phase. In step 2 the second echo must be unwrapped
against the first, scaled by the ratio of their echo times. A mismatched offset and field
then leave the intercept described in @sec:detect.

*The masks* must differ in how generous they are. $Omega$ covers the brain plus a
margin, because the unwrapper has to grow through the whole region of interest.
$Omega_"c"$ lies well inside $Omega$ and leaves out edge and low-signal voxels, because
the tails of the field distribution come from exactly those voxels (@sec:field).

*The weighted median* $op("med")^w$ is found by sorting the voxels by value and taking
the value at which the cumulative weight first reaches half the total. The exact
convention matters only when there is a tie, and then any deterministic choice will
do.

== Reference data <sec:data>

The failure described in @sec:fail can be reproduced on public data. The dataset
#link("https://openneuro.org/datasets/ds006131")[`ds006131`] (v2.0.1, "PAFIN") has
five echoes with $"TE"_0 = 14.2$ ms and $#dte = 24.73$ ms, so $delta = 2.68$ rad and
the half-wrap is $20.22$ Hz. In two of its 51 subjects, the bulk field is close enough
to that boundary for @eq:cg to choose wrongly on individual frames:

#defn(breakable: false)[
#set par(justify: false)
#set text(size: 9.5pt)
`ds006131/sub-<id>/ses-1/func/` \
`sub-<id>_ses-1_task-bao_dir-AP_run-01_echo-{1..5}_part-{mag,phase}_bold.nii.gz` \
#v(0.35em)
$hat(N) != 0$ on 19 of 243 frames for sub-20828 and on 158 of 243 for sub-24630.
]

Without the correction, the field-map time series of each subject jumps by a full wrap
on every affected frame. With it, neither series contains such a jump. The exact counts
depend on the masks, so treat them as a guide. What should hold for any implementation
is that these two subjects need a nonzero $hat(N)$ on a scattered subset of frames and
the other 49 do not. An implementation that returns $hat(N) = 0$ throughout for these
two has not reproduced the correction, and one that returns nonzero values for many
subjects is correcting too much.

#counter(heading).update(0)
#set heading(numbering: "A.1")

= Proof of Proposition 1 <app:alias>

#proof[
*Proof of #link(<prop:alias>)[Proposition 1].* It is enough to show that the unwrapped
predictions of any two candidates differ by whole turns, because $W$ then gives the
same value for both. Working modulo $2 pi$, @eq:offn and @eq:fldn give
$
  hat(theta)_N + 2 pi hat(f)_N t_e
    &equiv hat(theta)_0 - 2 pi k N + 2 pi (hat(f)_0 + N slash #dte) t_e \
    &= hat(theta)_0 + 2 pi hat(f)_0 t_e + 2 pi N (t_e slash #dte - k).
$
By @eq:spacing, $t_e slash #dte = k + e$, so the parenthesis equals the integer $e$ and
the final term is $2 pi N e$, a whole number of turns. #h(1fr) $qed$
]

== The geometry

// Drawing geometry in points. `y` is measured upward from the baseline and
// flipped at draw time. One whole turn is `turn` tall and candidate 0 gains
// `rise` per echo spacing, so the drawn k is te0 / dte-x.
#let pencil = {
  let te0 = 56.0
  let dte-x = 93.0
  let turn = 34.0
  let rise = 20.0
  let ypiv = 62.0
  let tend = 265.0
  let ox = 34.0
  let oy = 24.0
  let hbox = 224.0

  let echoes = (te0, te0 + dte-x, te0 + 2.0 * dte-x)

  let px(t) = (ox + t) * 1pt
  let py(y) = (hbox - oy - y) * 1pt
  let val(n, t) = ypiv + (rise + n * turn) / dte-x * (t - te0)

  let thin = (paint: luma(50), thickness: 0.9pt)
  let faint = (paint: luma(170), thickness: 0.4pt, dash: "dashed")
  let hair = (paint: luma(105), thickness: 0.4pt)

  let dot(t, y, filled) = place(
    dx: px(t) - 1.8pt,
    dy: py(y) - 1.8pt,
    circle(
      radius: 1.8pt,
      fill: if filled { black } else { white },
      stroke: 0.4pt + black,
    ),
  )

  // dimension line with end caps; `side` puts the label left (-1) or right (+1)
  let dim(t, ya, yb, label, side) = {
    place(line(start: (px(t), py(ya)), end: (px(t), py(yb)), stroke: hair))
    for y in (ya, yb) {
      place(line(
        start: (px(t) - 2pt, py(y)),
        end: (px(t) + 2pt, py(y)),
        stroke: hair,
      ))
    }
    place(
      dx: px(t) + (if side > 0 { 4pt } else { -26pt }),
      dy: py((ya + yb) / 2.0) - 5.5pt,
      box(
        width: 22pt,
        align(if side > 0 { left } else { right }, text(size: 8.5pt, label)),
      ),
    )
  }

  box(width: (ox + tend + 46.0) * 1pt, height: hbox * 1pt, {
    // baseline, and time guides drawn only up to the lowest candidate so they
    // never collide with the dimension lines
    place(line(
      start: (px(-8.0), py(6.0)),
      end: (px(tend + 6.0), py(6.0)),
      stroke: hair,
    ))
    for (t, lab) in (
      (0.0, $0$),
      (echoes.at(0), $"TE"_0$),
      (echoes.at(1), $"TE"_1$),
      (echoes.at(2), $"TE"_2$),
    ) {
      let low = calc.min(val(1, t), val(0, t), val(-1, t))
      place(line(start: (px(t), py(6.0)), end: (px(t), py(low - 6.0)), stroke: faint))
      place(
        dx: px(t) - 11pt,
        dy: py(-4.0),
        box(width: 22pt, align(center, text(size: 8.5pt, lab))),
      )
    }

    // the three candidate lines, labelled at the right
    for n in (1, 0, -1) {
      place(line(
        start: (px(0.0), py(val(n, 0.0))),
        end: (px(tend), py(val(n, tend))),
        stroke: thin,
      ))
      place(
        dx: px(tend) + 4pt,
        dy: py(val(n, tend)) - 5.5pt,
        text(size: 8.5pt, $N = #if n > 0 [$+1$] else if n == 0 [$0$] else [$-1$]$),
      )
    }

    // offsets at t = 0, the shared pivot, and the samples at later echoes
    for n in (1, 0, -1) {
      dot(0.0, val(n, 0.0), false)
      dot(echoes.at(1), val(n, echoes.at(1)), false)
      dot(echoes.at(2), val(n, echoes.at(2)), false)
    }
    dot(te0, ypiv, true)

    // the two step sizes, read straight off the picture
    dim(0.0, val(0, 0.0), val(1, 0.0), $2 pi k$, -1)
    dim(echoes.at(1), val(0, echoes.at(1)), val(1, echoes.at(1)), $2 pi$, 1)
    dim(echoes.at(2), val(0, echoes.at(2)), val(1, echoes.at(2)), $4 pi$, 1)

    // leader from an annotation in the empty upper left down to the pivot
    place(line(
      start: (px(te0 - 9.0), py(140.0)),
      end: (px(te0 + 1.0), py(68.0)),
      stroke: hair,
    ))
    place(dx: px(-6.0), dy: py(156.0), text(size: 8.5pt)[every candidate meets here])
    place(dx: px(-6.0), dy: py(202.0), text(size: 8.5pt)[unwrapped phase])
  })
}

#figure(pencil, caption: [
  Candidates as lines in phase against echo time, drawn for $k = 0.6$. All of
  them meet at $"TE"_0$, so the offset step $2 pi k$ is exactly the phase a
  one-wrap steeper slope gains by the first echo. Past $"TE"_0$ the lines
  separate by one further turn per echo spacing, so at echo $e$ they stand whole
  turns apart (open circles) and wrap to identical samples.
]) <fig:pencil>

#v(0.6em)

@fig:pencil shows the same result as a picture. Plotted against echo time, each
candidate is a straight line with intercept $hat(theta)_N$ and slope
$2 pi hat(f)_N$. At $t = "TE"_0$ the parenthesis in the last line of the proof is zero,
so every candidate takes the same value there,
$hat(theta)_0 + 2 pi hat(f)_0 "TE"_0$, and all the lines pass through one point. After
that point they separate by one turn per echo spacing, so at $t_e$ candidate $N$ is
$2 pi N e$ away from candidate $0$. Wrapped phase cannot register a whole turn, so every
line reproduces the same measured samples.

The picture also explains the sizes of the two steps. For two candidates to differ by
whole turns at every echo, their slopes must differ by a whole number of turns per echo
spacing. The smallest such difference is one turn, which is the field step
$1 slash #dte$. A line that is steeper by this amount gains an extra $2 pi k$ between
$t = 0$ and the first echo, so its offset must start $2 pi k$ lower for the two lines
to meet there.

== Consequences

*The rule is unavoidable.* The candidates predict identical data, so no statistic
computed from the phase can rank them. Every implementation has to add an assumption
of the same kind as @eq:half.

*A longer echo train does not help.* The candidates agree at every echo, so five echoes
constrain $N$ no better than two. This follows from the even spacing in @eq:spacing and
is not true of phase imaging in general, but an EPI train is evenly spaced by
construction.

*Only the candidates themselves are undetectable.*
#link(<prop:alias>)[Proposition 1] applies to an offset paired with the field of the
same $N$, as defined in @eq:offn and @eq:fldn. It does not protect a pair taken from two
different candidates. Such a mismatch can be detected, and @sec:detect describes how. A
wrong choice whose offset and field match cannot.
