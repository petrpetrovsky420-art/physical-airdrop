// GLSL for the "Physical AirDrop" particle transition.
//
// uTransition: 0.0 = tight, swirling particle cluster around uHand (world space)
//              1.0 = every point at its true reconstructed position (modelMatrix * position)
// Each point follows a quadratic Bezier hand -> floor (below its target) -> target, so the burst
// first spreads across the floor plane and then rises into the scene. Easing is ease-out cubic
// with a small per-point stagger; colour shifts from #00FF88 to the real RGB near the end.

// 3D simplex noise: Ashima Arts / Stefan Gustavson (MIT, github.com/ashima/webgl-noise)
const noise = /* glsl */ `
vec3 mod289(vec3 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 mod289(vec4 x) { return x - floor(x * (1.0 / 289.0)) * 289.0; }
vec4 permute(vec4 x) { return mod289(((x * 34.0) + 10.0) * x); }
vec4 taylorInvSqrt(vec4 r) { return 1.79284291400159 - 0.85373472095314 * r; }
float snoise(vec3 v) {
  const vec2 C = vec2(1.0 / 6.0, 1.0 / 3.0);
  const vec4 D = vec4(0.0, 0.5, 1.0, 2.0);
  vec3 i = floor(v + dot(v, C.yyy));
  vec3 x0 = v - i + dot(i, C.xxx);
  vec3 g = step(x0.yzx, x0.xyz);
  vec3 l = 1.0 - g;
  vec3 i1 = min(g.xyz, l.zxy);
  vec3 i2 = max(g.xyz, l.zxy);
  vec3 x1 = x0 - i1 + C.xxx;
  vec3 x2 = x0 - i2 + C.yyy;
  vec3 x3 = x0 - D.yyy;
  i = mod289(i);
  vec4 p = permute(permute(permute(i.z + vec4(0.0, i1.z, i2.z, 1.0)) + i.y + vec4(0.0, i1.y, i2.y, 1.0))
           + i.x + vec4(0.0, i1.x, i2.x, 1.0));
  float n_ = 0.142857142857;
  vec3 ns = n_ * D.wyz - D.xzx;
  vec4 j = p - 49.0 * floor(p * ns.z * ns.z);
  vec4 x_ = floor(j * ns.z);
  vec4 y_ = floor(j - 7.0 * x_);
  vec4 x = x_ * ns.x + ns.yyyy;
  vec4 y = y_ * ns.x + ns.yyyy;
  vec4 h = 1.0 - abs(x) - abs(y);
  vec4 b0 = vec4(x.xy, y.xy);
  vec4 b1 = vec4(x.zw, y.zw);
  vec4 s0 = floor(b0) * 2.0 + 1.0;
  vec4 s1 = floor(b1) * 2.0 + 1.0;
  vec4 sh = -step(h, vec4(0.0));
  vec4 a0 = b0.xzyw + s0.xzyw * sh.xxyy;
  vec4 a1 = b1.xzyw + s1.xzyw * sh.zzww;
  vec3 p0 = vec3(a0.xy, h.x);
  vec3 p1 = vec3(a0.zw, h.y);
  vec3 p2 = vec3(a1.xy, h.z);
  vec3 p3 = vec3(a1.zw, h.w);
  vec4 norm = taylorInvSqrt(vec4(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3)));
  p0 *= norm.x; p1 *= norm.y; p2 *= norm.z; p3 *= norm.w;
  vec4 m = max(0.5 - vec4(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), 0.0);
  m = m * m;
  return 105.0 * dot(m * m, vec4(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

// Divergence-free curl noise as grad(a) x grad(b) of two simplex potentials (8 noise taps).
vec3 curlNoise(vec3 p) {
  const float e = 0.1;
  vec3 q = p + vec3(31.416, 17.17, 9.73);
  float a = snoise(p), b = snoise(q);
  vec3 ga = vec3(snoise(p + vec3(e, 0.0, 0.0)) - a, snoise(p + vec3(0.0, e, 0.0)) - a, snoise(p + vec3(0.0, 0.0, e)) - a);
  vec3 gb = vec3(snoise(q + vec3(e, 0.0, 0.0)) - b, snoise(q + vec3(0.0, e, 0.0)) - b, snoise(q + vec3(0.0, 0.0, e)) - b);
  return cross(ga, gb) / (e * e);
}
`;

export const vertexShader = /* glsl */ `
uniform float uTransition;
uniform float uTime;
uniform vec3 uHand;
uniform float uSphereRadius;
uniform float uFloorY;
uniform float uArc;
uniform float uPointSize;
uniform float uSphereSize;
uniform float uModelScale;
uniform float uViewportHeight;
uniform float uFlat;        // 1 = scene squashed into the flat photo it came from (the "card")
uniform float uFlatDepth;   // distance of that photo plane from the camera (model units)
uniform vec3 uCamPos;       // original photo camera in model space
uniform vec3 uCamFwd;       // its viewing direction (the photo may have been taken looking down)
uniform float uRevealRadius; // drop: radius (m) of the wave that grows the scene out of the landing point
uniform float uNeon;        // 0 = particles keep the photo's colours, 1 = neon green cluster

attribute vec3 aColor;
attribute vec3 aSphere;
attribute float aRand;
attribute float aSize; // per-point splat diameter in metres (scene scale)

varying vec3 vColor;
varying float vGlow;
varying float vViewZ;

${noise}

mat3 rotY(float a) { float c = cos(a), s = sin(a); return mat3(c, 0.0, -s, 0.0, 1.0, 0.0, s, 0.0, c); }

void main() {
  // Photo card: perspective-project each point back onto a plane in front of the photo camera.
  vec3 p = position;
  float flatScale = 1.0;
  if (uFlat > 0.0) {
    // Express the point in the photo camera's own frame, then project it onto an upright card.
    vec3 f = normalize(uCamFwd);
    vec3 r = normalize(cross(f, vec3(0.0, 1.0, 0.0)));
    vec3 u = cross(r, f);
    vec3 rel = position - uCamPos;
    vec3 rc = vec3(dot(rel, r), dot(rel, u), dot(rel, f));
    float dz = max(rc.z, 0.3);
    vec3 flatP = uCamPos + vec3(rc.xy * (uFlatDepth / dz), -uFlatDepth);
    p = mix(position, flatP, uFlat);
    flatScale = mix(1.0, uFlatDepth / dz, uFlat);
  }
  vec3 target = (modelMatrix * vec4(p, 1.0)).xyz;
  vec3 world = target;
  float e = 1.0;

  if (uTransition < 0.9999) {
    // Drop (uArc = 1): the scene grows outwards from the landing point (uHand) in a wave.
    // Grab (uArc = 0): short random stagger. Then ease-out cubic.
    float dist = clamp(length(target.xz - uHand.xz) / uRevealRadius, 0.0, 1.0);
    float delay = mix(aRand * 0.25, dist * 0.55 + aRand * 0.1, uArc);
    float span = mix(0.75, 0.35, uArc);
    float d = clamp((uTransition - delay) / span, 0.0, 1.0);
    e = 1.0 - pow(1.0 - d, 3.0);

    // Swirling curl-noise sphere around the hand.
    vec3 s = aSphere;
    vec3 swirl = curlNoise(s * 1.6 + vec3(0.0, uTime * 0.35, aRand)) * 0.12;
    vec3 dir = normalize(rotY(uTime * (0.8 + aRand)) * (s + swirl));
    float r = uSphereRadius * (0.45 + 0.55 * fract(aRand * 7.13));
    vec3 sphereP = uHand + dir * r;

    // Control point: on the floor plane right under the target (burst across the floor),
    // blended with the straight-line midpoint for the reverse "grab" collapse (uArc = 0).
    vec3 floorCtrl = vec3(target.x, uFloorY + 0.02, target.z);
    vec3 ctrl = mix((sphereP + target) * 0.5, floorCtrl, uArc);
    float ie = 1.0 - e;
    world = ie * ie * sphereP + 2.0 * ie * e * ctrl + e * e * target;
  }

  vec4 mv = viewMatrix * vec4(world, 1.0);
  gl_Position = projectionMatrix * mv;
  vViewZ = -mv.z;

  float sizeWorld = mix(uSphereSize, aSize * flatScale * uPointSize * uModelScale, e) * (1.0 + 0.6 * sin(3.14159 * e));
  gl_PointSize = clamp(sizeWorld * projectionMatrix[1][1] * 0.5 * uViewportHeight / max(-mv.z, 0.01), 1.0, 64.0);

  // In flight the particles keep the photo's own colours (slightly brightened, optional neon tint).
  vec3 neon = vec3(0.0, 1.0, 0.533) * (1.2 + 0.4 * aRand);
  vec3 cluster = mix(min(aColor * 1.15 + 0.03, vec3(1.0)), neon, uNeon);
  float c = smoothstep(0.55, 1.0, e);
  vColor = mix(cluster, aColor, c);
  vGlow = (1.0 - c) * 0.6;
}
`;

export const fragmentShader = /* glsl */ `
uniform float uAlpha; // < 1: dissolve (screen-door) while the Gaussian splats fade in
// Real-world occlusion from the phone's depth sensing (WebXR depth-sensing, CPU path): anything real
// closer than uOccMax metres (your hand) and in front of a point hides it, so the camera image shows.
uniform sampler2D uDepth;   // metres, R channel
uniform mat4 uDepthUv;      // normDepthBufferFromNormView
uniform float uDepthOn;
uniform float uOccMax;
uniform vec2 uViewport;     // framebuffer size in pixels
uniform float uDepthViz;    // ?depthviz: tint points red where something real is within uOccMax
varying vec3 vColor;
varying float vGlow;
varying float vViewZ;
void main() {
  if (uDepthOn > 0.5) {
    vec2 uv = gl_FragCoord.xy / uViewport;
    vec2 nv = vec2(uv.x, 1.0 - uv.y); // normalized view coords: origin top-left, y down
    vec2 duv = (uDepthUv * vec4(nv, 0.0, 1.0)).xy;
    float real = texture2D(uDepth, duv).r;
    bool near = real > 0.05 && real < uOccMax;
    if (uDepthViz > 0.5) {
      if (near) { gl_FragColor = vec4(1.0, 0.1, 0.1, 1.0); return; }
    } else if (near && real < vViewZ - 0.03) discard;
  }
  if (uAlpha < 0.999) {
    float h = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    if (h > uAlpha) discard;
  }
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(p, p);
  if (r2 > 1.0) discard;
  float core = mix(1.0, exp(-r2 * 3.0) * 1.6 + 0.15, vGlow);
  gl_FragColor = vec4(vColor * core, 1.0);
}
`;
