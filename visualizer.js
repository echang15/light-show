// Full-screen visuals for the show. Shares S, blob, surfaces, pos(), led(), post(), base and LABEL with index.html.
// Each look has its own scene. Colours come from the rendered light data, timing from the song's beats.
// The song has about three beats a second, so beats drive size and movement, never whole-screen flashes.
const viz = (() => {
  const MODES = ["candle", "bells", "comets", "wipe", "meters", "explosion", "snowfall", "build", "candycane", "pingpong", "stack", "finale"];
  const ROOM = 64, NOTES = 14, STEP = .25, MAXPX = 2.4e6;
  // How each scene moves the previous picture: zoom, turn, drift x, drift y, and how much is left after a second.
  const FLOW = { candle: [.02, 0, 0, .10, .05], bells: [.05, 0, 0, 0, 2e-5], comets: [.03, .02, 0, 0, .16], wipe: [0, 0, 0, 0, 1e-9],
    meters: [.05, 0, 0, 0, 3e-4], explosion: [.45, .03, 0, 0, 1e-3], snowfall: [0, 0, 0, 0, 1e-7], build: [.35, .12, 0, 0, 3e-5],
    candycane: [0, 0, 0, 0, .0005], pingpong: [.05, 0, 0, 0, 2e-4], stack: [0, 0, 0, 0, 1e-12], finale: [.02, 0, 0, .01, .10] };
  const VERT = `#version 300 es
  void main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);gl_Position=vec4(p*2.-1.,0.,1.);}`;
  const SCENE = `#version 300 es
  precision highp float; precision highp int; out vec4 o;
  uniform sampler2D prev,bands; uniform vec2 res; uniform vec4 flow; uniform float keep;
  uniform int mode; uniform float wall,since,sb,total,sp,rms,bass,dark; uniform vec3 A,B,C,M,G,L;
  uniform vec4 N[${NOTES}]; uniform float bassAmp;
  const float TAU=6.2831853; const vec3 W=vec3(1.,.93,.82);
  float h1(float n){return fract(sin(n*12.9898)*43758.5453);}
  float h2(vec2 v){return fract(sin(dot(v,vec2(127.1,311.7)))*43758.5453);}
  float glow(float d,float r){return r*r/(d*d+r*r);}
  float noise(vec2 v){vec2 i=floor(v),f=fract(v);f=f*f*(3.-2.*f);return mix(mix(h2(i),h2(i+vec2(1,0)),f.x),mix(h2(i+vec2(0,1)),h2(i+1.),f.x),f.y);}
  float band(float x){return texture(bands,vec2(clamp(x,0.,1.)*.9375+.03125,.5)).r;}
  void main(){
    vec2 uv=gl_FragCoord.xy/res; float a=res.x/res.y; vec2 p=(uv-.5)*vec2(a,1.);
    float cs=cos(flow.y),sn=sin(flow.y); vec2 q=mat2(cs,-sn,sn,cs)*p*(1.-flow.x)-flow.zw;
    vec3 old=texture(prev,q/vec2(a,1.)+.5).rgb*keep, c=vec3(0.);
    float bar=sb/3., r=length(p), ang=atan(p.y,p.x);
    if(mode==0){                                   // warm flames wake one by one and swell with the volume
      for(int i=0;i<9;i++){float f=float(i),wake=clamp(sp*10.-abs(f-4.)*2.+.8,0.,1.);
        vec2 at=vec2((f-4.)/9.*a,-.12+.05*sin(wall*.5+f*2.1)); vec2 d=p-at; d.x+=.02*sin(wall*2.3+f*4.+d.y*9.); d.y*=d.y>0.?.45:1.1;
        c+=mix(A,C,h1(f)*.5)*wake*glow(length(d),.02+.085*rms)*.9;}
      c+=A*.07*noise(p*2.5+vec2(0.,-wall*.25))*rms;
    }else if(mode==1){                             // the four-note bell tune, one ring for every note
      float b0=floor(bar);
      for(int j=0;j<2;j++)for(int i=0;i<4;i++){float b=b0-float(j),f=float(i); if(b<0.)continue;
        float start=i==0?0.:i==1?1.:i==2?1.5:2.;
        float age=sb-b*3.-start; if(age<0.)continue;
        float k=mod(floor(b/4.),2.)<.5?f:3.-f; vec2 at=vec2((k-1.5)*a*.23,.05*cos(k*2.)); float d=length(p-at);
        vec3 col=mod(b,2.)<.5?A:B; float R=.06+.17*age;
        c+=col*exp(-pow((d-R)/(.006+.006*age),2.))*exp(-age*.75)+mix(col,W,.4)*glow(d,.035)*exp(-age*1.4);}
      c+=B*.05*(.5+.5*sin(r*9.-wall*.8));
    }else if(mode==2){                             // comets cross the room, the lights' own timing
      float lap=floor(bar/2.),f=fract(bar/2.);
      for(int i=0;i<2;i++){float fl=float(i); if(bar<8.&&mod(lap,2.)!=fl)continue;
        for(int j=0;j<5;j++){float g=f*1.35-float(j)*.012,x=(fl<.5?g:1.-g)-.5; vec2 at=vec2(x*a,.24*sin(x*5.+lap*1.7+fl*2.));
          float d=length(p-at); c+=(fl<.5?A:B)*glow(d,.024-float(j)*.003)*1.1; if(j==0)c+=W*glow(d,.012);}}
      vec2 g=p*14.; float s=h2(floor(g)); c+=C*step(.965,s)*glow(length(fract(g)-.5),.06)*(.35+.25*sin(wall*2.+s*90.));
    }else if(mode==3){                             // a wall of colour with a rippling edge
      float k=floor(bar/2.),f=fract(bar/2.); bool ev=mod(k,2.)<.5;
      float x=mod(bar,16.)<8.?uv.x:uv.y; if(!ev)x=1.-x;
      float along=mod(bar,16.)<8.?uv.y*2.:uv.x*2.*a*.5;
      float front=f*1.12-.04+.018*sin(along*7.+wall*2.)*(1.+2.*bass),z=x-front;
      vec3 nw=ev?A:B,od=ev?B:A*step(.5,k); float t=noise(vec2(z*9.,along*2.5+wall*.3)),fold=pow(.5+.5*sin(z*42.+t*5.),3.);
      c=(z<0.?nw*(.20+.36*fold*(.6+band(uv.y))):od*(.14+.16*fold))+W*exp(-pow(z/.007,2.))+nw*exp(-abs(z)*16.)*.45;
    }else if(mode==4){                             // mirrored spectrum
      float n=40.,x=abs(uv.x-.5)*2.,i=floor(x*n)/n,v=band(i)*.42+.012,y=abs(p.y),seg=fract(y*36.);
      float on=step(y,v)*smoothstep(.0,.12,fract(x*n))*smoothstep(1.,.82,fract(x*n))*smoothstep(0.,.15,seg)*smoothstep(1.,.75,seg);
      c=on*(y<.16?A:y<.29?B:C)*.85+W*exp(-pow((y-v-.012)/.004,2.))*.7*smoothstep(1.,.82,fract(x*n));
      c+=A*.05*band(i)*exp(-abs(y-v)*7.);
    }else if(mode==5){                             // a burst every two bars, with sparks thrown outwards
      float k=floor(bar/2.),f=fract(bar/2.),R=1.35*(1.-pow(1.-f,1.7))*a*.52;
      float rays=pow(noise(vec2(ang*9.+k*7.,k*3.)),3.)*1.6;
      c=mix(A,B,.3)*exp(-pow((r-R)/(.012+.05*f),2.))*(1.-f*.7)+W*exp(-pow((r-R)/.007,2.))*(1.-f)*.8;
      c+=A*rays*smoothstep(R,R*.35,r)*exp(-r*1.6)*(1.-f)*.9;
      for(int i=0;i<18;i++){float s=float(i)+k*31.,g=h1(s)*TAU,v=.5+.6*h1(s+.7); vec2 at=vec2(cos(g),sin(g))*R*v; c+=mix(A,C,h1(s+.3))*glow(length(p-at),.007)*(1.-f);}
      c+=B*glow(r,.05+.05*bass)*.5;
    }else if(mode==6){                             // snow at four depths
      c=A*(.05+.10*noise(vec2(p.x*1.6+wall*.06,p.y*2.-wall*.03))+.08*exp(-uv.y*3.));
      for(int i=0;i<4;i++){float f=float(i),z=5.+f*4.; vec2 g=p*z+vec2(sin(wall*.3+f)*.4+f*3.7,since*(1.5-.1*f)); vec2 id=floor(g); float s=h2(id+f*19.);
        vec2 d=fract(g)-.5-vec2(.3*sin(s*40.+wall*.7),.3*(h1(s*9.)-.5)); c+=mix(C,W,.35)*step(.55,s)*smoothstep(.13+.05*rms,.0,length(d))*(1.1-.2*f);}
    }else if(mode==7){                             // a tunnel that speeds up while the light climbs, then darkness
      float whole=floor(sb),f=fract(sb),front=min(1.,(whole+min(1.,f*3.))/(total-2.)); vec3 col=mix(A,B,sp);
      float depth=log(max(r,.004)),turn=sb*(.12+.5*sp*sp);
      float ring=pow(.5+.5*sin(depth*9.-turn*TAU),10.),spoke=.55+.45*cos(ang*12.+depth*3.+turn*2.);
      c=col*ring*spoke*smoothstep(.02,.3,r)*(.25+.75*sp);
      float y=uv.y-front; c+=col*(y<0.?.10+.16*pow(.5+.5*sin(p.x*26.+sb*sp*2.),4.):0.)+W*exp(-pow(y/.005,2.))*.8+col*exp(-abs(y)*13.)*.35;
    }else if(mode==8){                             // a candy cane twist, turning one way and then back
      float t=mod(bar,8.),mv=t<4.?t:8.-t,s=sin(ang*4.+log(r+.02)*5.5-mv*TAU*.5+.25*sin(sb*TAU/3.)*bass),e=fwidth(s)*1.5+.05;
      c=mix(B*.62,A*.78,smoothstep(-e,e,s))*(.35+.65*smoothstep(0.,.55,r))*(.8+.2*sqrt(1.-min(1.,s*s*.9)));
      c+=W*glow(r,.03+.03*bass)*.6;
    }else if(mode==9){                             // a ball thrown from side to side; each catch rings out
      float k=floor(bar),f=fract(bar),dir=mod(k,2.)<.5?-1.:1.; vec3 col=dir<0.?A:B,ot=dir<0.?B:A;
      vec2 here=vec2(dir*a*.27,-.08),there=vec2(-here.x,-.08); float d=length(p-here);
      for(int i=0;i<3;i++){float g=f*1.1-float(i)*.13; if(g>0.)c+=col*exp(-pow((d-g*.62)/(.008+.02*g),2.))*(1.-f)*.9;}
      vec2 ball=mix(here,there,smoothstep(.25,1.,f))+vec2(0.,.30*sin(smoothstep(.25,1.,f)*3.14159)); c+=mix(mix(col,ot,f),W,.45)*glow(length(p-ball),.028);
      c+=col*.20*exp(-d*2.4)*(1.-f)+ot*.05*exp(-length(p-there)*2.4);
    }else if(mode==10){                            // one block a beat, building a wall
      float n=12.,m=floor(mod(sb,n)),f=fract(sb),i=floor((1.-uv.x)*n),fx=fract((1.-uv.x)*n); vec3 cols[3]=vec3[3](A,B,C);
      float hgt=.20+.16*band(i/n),box=smoothstep(.04,.09,fx)*smoothstep(.96,.91,fx)*smoothstep(hgt,hgt-.012,abs(p.y));
      if(i<m)c=cols[int(mod(i,3.))]*box*(.55+.35*smoothstep(.0,hgt,abs(p.y)));
      float lead=min(1.,f/.8)*(1.-m/n),x=(lead-uv.x)*n; if(x>0.&&x<1.)c=max(c,(cols[int(mod(m,3.))]*.7+W*.25)*smoothstep(.0,.08,x)*smoothstep(1.,.92,x)*smoothstep(.2,.188,abs(p.y)));
    }else{                                         // a sky of lights that go out one at a time
      for(int i=0;i<60;i++){float f=float(i); vec2 at=vec2((h1(f+1.)-.5)*a*.96,h1(f+7.)-.5); float on=1.-smoothstep(0.,.05,sp*1.08-.12-h1(f+3.)*.9);
        c+=mix(A,W,h1(f)*.7)*on*glow(length(p-at),.006+.007*h1(f+5.))*(.8+.2*sin(wall*1.5+f));}
    }
    for(int i=0;i<${NOTES};i++){vec4 n=N[i]; if(n.z<=0.)continue;            // every written note, in its own light's colour
      vec2 at=vec2((n.x-.5)*a*.86,(n.w<.5?.16:-.24)+(n.x-.5)*.18); vec2 d=p-at; float w=n.w<.5?1.:.75;
      c+=(n.w<.5?M:G)*n.z*w*(glow(length(d),.016)*.9+exp(-abs(d.x)*(230.-110.*n.z))*exp(-abs(d.y)*9.)*.5);}
    float wy=p.y+.43-bassAmp*.05*sin(p.x*7.+wall*5.)*cos(p.x*2.3-wall*1.7); c+=L*bassAmp*(glow(wy,.007)*.7+exp(-abs(wy)*26.)*.22);
    o=vec4(max(old,min(c,vec3(1.6)))*dark,1.);
  }`;
  const FINAL = `#version 300 es
  precision highp float; out vec4 o; uniform sampler2D pic,room; uniform vec2 res; uniform float dark,lift;
  void main(){vec2 uv=gl_FragCoord.xy/res; vec3 c=textureLod(pic,uv,0.).rgb;
    c+=textureLod(pic,uv,3.).rgb*.22+textureLod(pic,uv,4.).rgb*.20+textureLod(pic,uv,5.).rgb*.18+textureLod(pic,uv,6.).rgb*.12;
    vec3 l=texture(room,vec2(uv.x,.5)).rgb; c+=l*(exp(-uv.y*8.)*.42+exp(-(1.-uv.y)*12.)*.22)*dark;   // the real lights, left to right
    c=1.-exp(-c*(1.25+.2*lift)); c*=1.-.35*pow(length(uv-.5)*1.3,2.5);
    o=vec4(c+(fract(sin(dot(gl_FragCoord.xy,vec2(12.9898,78.233)))*43758.5453)-.5)/255.,1.);}`;

  let gl, scene, final, tex = {}, buf = [], size = [0, 0], scale = 1, on = false, music = null, readyFor = -1, loading = false;
  let bins, pal, cues, tracks, smooth = {}, room, slow = 0, last = 0, wall = 0, hideAt = 0, wake = null, flip = 0, raf = 0, failed = "";
  const box = el("div", { id: "viz", hidden: true, tabIndex: -1 }), cv = el("canvas"), bar = el("div", { className: "vbar" });
  const name = el("b"), clock = el("span", { className: "dim" }), note = el("p", { className: "vnote" });
  const playB = el("button", { className: "primary", onclick: () => $("play").onclick() }), exitB = el("button", { textContent: "Exit", onclick: () => close() });
  box.setAttribute("role", "dialog"); box.setAttribute("aria-label", "Visualizer"); note.setAttribute("role", "status");
  bar.append(playB, name, clock, exitB); box.append(cv, note, bar); document.body.append(box);

  // --- song data
  const at = (list, t, k = 0) => { let a = 0, b = list.length; while (a < b) { const m = (a + b) >> 1; if ((k === null ? list[m] : list[m][k]) <= t) a = m + 1; else b = m } return a };
  const beatAt = t => { const b = music.beats, i = at(b, t, null); if (!i) return (t - b[0]) / .325 - music.phase;
    if (i >= b.length) return b.length - 1 - music.phase; return i - 1 + (t - b[i - 1]) / (b[i] - b[i - 1]) - music.phase };
  async function prepare() {
    if (loading || !blob || readyFor === ver) return; loading = true;
    try {
      const want = ver, r = await fetch("/api/music?v=" + want); if (!r.ok) throw 0; const m = await r.json();
      if (want !== ver || !blob) return;
      m.bands = Uint8Array.from(atob(m.bands), c => c.charCodeAt(0)); music = m;
      const first = m.beats.filter((_, i) => i >= m.phase && (i - m.phase) % 3 == 0), near = t => first.reduce((a, b) => Math.abs(b - t) < Math.abs(a - t) ? b : a, first[0]);
      cues = S.cues.map(([t, k]) => [t ? near(t) : 0, k]);
      tracks = Object.entries(m.parts).filter(([, n]) => n.length).map(([role, notes]) => { const p = notes.map(n => n[2]); return { role, notes, lo: Math.min(...p), hi: Math.max(...p), long: Math.max(...notes.map(n => n[1] - n[0])) } });
      lights(); palette(); readyFor = want; failed = "";
    } catch { failed = "Could not load the song data." } finally { loading = false }
  }
  const lit = () => S.preview_devices.map((d, i) => ({ d, s: surfaces[i] })).filter(x => x.d.enabled !== false && x.s);
  function lights() {                              // which light data lands where along the bottom of the screen
    const maps = Object.fromEntries(S.devices.map(d => [d.ip, d.map])); bins = Array.from({ length: ROOM }, () => []);
    for (const { d, s } of lit()) { const m = maps[d.ip]; if (!m) continue;
      for (let i = 0; i < s.n; i += s.m ? 16 : 2) { const x = s.m ? (m.p[0] + m.p[2]) / 2 + ((i % 32) / 32 - .5) * .1 : led(m, i / (s.n - 1))[0]; bins[Math.max(0, Math.min(ROOM - 1, Math.floor(x * ROOM)))].push(s.at + i) } }
    room = new Float32Array(ROOM * 3);
  }
  const redness = c => c[0] - (c[1] + c[2]) * .7, light = c => Math.min(...c);
  function palette() {                             // the three main colours of the lights, four times a second
    const stride = S.stride * 3, frames = Math.floor(blob.length / stride), all = lit(), n = Math.ceil(S.duration / STEP); let was = null; pal = [];
    const sharing = all.filter(x => !(music.parts[x.d.role] || []).length), use = sharing.length ? sharing : all;
    for (let k = 0; k < n; k++) {
      const h = Array.from({ length: 13 }, () => [0, 0, 0, 0]);
      for (let j = -2; j <= 2; j++) { const f = Math.max(0, Math.min(frames - 1, Math.round((k * STEP + j * .2) * S.fps))) * stride;
        for (const { s } of use) for (let i = 0; i < s.n; i += s.m ? 13 : 2) { const q = f + (s.at + i) * 3, R = blob[q], G = blob[q + 1], B = blob[q + 2], v = Math.max(R, G, B); if (v < 24) continue;
          const d = v - Math.min(R, G, B); let b = 12; if (d > v * .4) b = Math.floor((((v == R ? (G - B) / d : v == G ? 2 + (B - R) / d : 4 + (R - G) / d) + 6.5) % 6) * 2);
          const o = h[b], w = s.m ? .5 : 1; o[0] += R * w; o[1] += G * w; o[2] += B * w; o[3] += v * w } }
      const top = h.filter(o => o[3]).sort((a, b) => b[3] - a[3]); let c = top.filter(o => o[3] > top[0][3] * .05).slice(0, 3).map(o => { const v = Math.max(o[0], o[1], o[2]); return [o[0] / v, o[1] / v, o[2] / v] });
      if (!c.length) c = was ? was.map(x => [...x]) : [[1, .6, .2]];
      while (c.length < 3) c.push(c[c.length - 1].map(v => v * .55 + .4));
      const look = [...cues].reverse().find(q => q[0] <= k * STEP + .01)[1];
      if (look == "wipe" || look == "pingpong" || look == "candycane") c.sort((a, b) => redness(b) - redness(a));
      if (look == "candycane") { const w = light(c[1]) > light(c[2]) ? 1 : 2; c = [c[0], c[w], c[3 - w]] }
      else if (look == "meters") c.sort((a, b) => redness(a) - redness(b));
      else if (look == "snowfall") c.sort((a, b) => light(a) - light(b));
      else if (was && !["wipe", "pingpong"].includes(look)) { const left = [...c]; c = was.map(w => { let b = 0; left.forEach((x, i) => { const D = y => y.reduce((s, v, j) => s + (v - w[j]) ** 2, 0); if (D(x) < D(left[b])) b = i }); return left.splice(b, 1)[0] }) }
      pal.push(was = c) }
  }

  // --- drawing
  function program(fs) { const p = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, VERT], [gl.FRAGMENT_SHADER, fs]]) { const h = gl.createShader(t); gl.shaderSource(h, s); gl.compileShader(h); gl.attachShader(p, h);
      if (!gl.getShaderParameter(h, gl.COMPILE_STATUS) && !gl.isContextLost()) console.error(gl.getShaderInfoLog(h)) }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error("shader"); const u = {}; return { p, u: n => u[n] ??= gl.getUniformLocation(p, n) } }
  function texture(w, h, inner, fmt, type, mip) { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, inner, w, h, 0, fmt, type, null);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); return t }
  function start() {
    gl = cv.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance" }); if (!gl) throw Error("no WebGL");
    gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float");
    scene = program(SCENE); final = program(FINAL); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.bindVertexArray(gl.createVertexArray());
    tex.bands = texture(16, 1, gl.R8, gl.RED, gl.UNSIGNED_BYTE); tex.room = texture(ROOM, 1, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE); size = [0, 0]; buf = [] }
  function resize() {
    const r = devicePixelRatio || 1, W = cv.clientWidth * r, H = cv.clientHeight * r; if (!W || !H) return false;
    const k = Math.min(1, Math.sqrt(MAXPX / (W * H))) * scale, w = Math.max(2, Math.round(W * k)), h = Math.max(2, Math.round(H * k));
    if (w === size[0] && h === size[1]) return true;
    size = [cv.width, cv.height] = [w, h]; buf.forEach(b => { gl.deleteTexture(b.t); gl.deleteFramebuffer(b.f) });
    buf = [0, 1].map(() => { const make = (i, y) => { const t = texture(w, h, i, gl.RGBA, y, true), f = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); return { t, f } };
      let b = make(gl.RGBA16F, gl.HALF_FLOAT); if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) b = make(gl.RGBA8, gl.UNSIGNED_BYTE);
      gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT); gl.bindTexture(gl.TEXTURE_2D, b.t); gl.generateMipmap(gl.TEXTURE_2D); return b });
    return true }
  const ease = (key, to, dt, tau) => { const k = 1 - Math.exp(-dt / tau); return smooth[key] = smooth[key] ? smooth[key].map((v, i) => v + (to[i] - v) * k) : [...to] };
  const brightest = (role, f) => { let best = 40, c = null; for (const { d, s } of lit()) if (d.role === role) for (let i = 0; i < s.n; i++) { const q = f + (s.at + i) * 3, v = Math.max(blob[q], blob[q + 1], blob[q + 2]); if (v > best) { best = v; c = [blob[q] / v, blob[q + 1] / v, blob[q + 2] / v] } } return c };
  function frame(now) {
    if (!on) return; raf = requestAnimationFrame(frame);
    const dt = Math.min(.1, Math.max(.001, (now - last) / 1000)); last = now; wall += dt;
    if (readyFor !== ver) prepare();
    const t = pos(); playB.textContent = base.playing ? "Pause" : "Play"; clock.textContent = fmt(t) + " / " + fmt(S.duration);
    const show = now < hideAt || bar.contains(document.activeElement); bar.classList.toggle("off", !show); box.classList.toggle("quiet", !show);
    const say = failed || ($("msg").hidden ? "" : $("msg").textContent) || (!music || !pal ? "Getting the show ready…" : base.playing ? "" : "Press Space to play"); if (note.textContent !== say) note.textContent = say;
    if (!music || !pal || !gl || gl.isContextLost() || !resize()) return;
    if (dt > .024 && !document.hidden) { if (++slow > 45 && scale > .4) { scale *= .8; slow = 0 } } else slow = Math.max(0, slow - 1);   // too slow: draw fewer pixels
    let ci = 0; cues.forEach((c, i) => { if (c[0] <= t + 1e-6) ci = i }); const [from, look] = cues[ci], to = cues[ci + 1]?.[0] ?? S.duration;
    name.textContent = LABEL[look];
    const sb = Math.max(0, beatAt(t) - beatAt(from)), total = Math.max(3, beatAt(to) - beatAt(from)), sp = (t - from) / (to - from), n16 = music.bands.length / 16;
    const bf = Math.max(0, Math.min(n16 - 1, Math.floor(t * music.fps))), bands = ease("bands", Array.from(music.bands.subarray(bf * 16, bf * 16 + 16)), dt, .05);
    const bass = (bands[0] + bands[1] + bands[2]) / 765, rms = ease("rms", [bands.reduce((a, b) => a + b) / 4080], dt, .12)[0];
    const stride = S.stride * 3, f = Math.max(0, Math.min(Math.floor(blob.length / stride) - 1, Math.floor(t * S.fps))) * stride, k = 1 - Math.exp(-dt / .09);
    const px = new Uint8Array(ROOM * 4), got = bins.map(b => { if (!b.length) return null; const s = [0, 0, 0]; for (const i of b) for (let c = 0; c < 3; c++) s[c] += blob[f + i * 3 + c]; return s.map(v => v / b.length) });
    for (let i = 0; i < ROOM; i++) { let s = [0, 0, 0], w = 0; for (let j = 0; j < ROOM; j++) if (got[j]) { const g = Math.exp(-(((i - j) / 2.5) ** 2)) + 1e-5; w += g; for (let c = 0; c < 3; c++) s[c] += got[j][c] * g }
      for (let c = 0; c < 3; c++) { room[i * 3 + c] += ((w ? s[c] / w : 0) - room[i * 3 + c]) * k; px[i * 4 + c] = room[i * 3 + c] } px[i * 4 + 3] = 255 }
    const P = pal[Math.max(0, Math.min(pal.length - 1, Math.floor(t / STEP)))], col = P.map((c, i) => ease("c" + i, c, dt, .18));
    const N = new Float32Array(NOTES * 4); let at4 = 0, amp = 0;
    for (const tr of tracks) { const end = at(tr.notes, t); for (let i = end - 1; i >= 0 && t - tr.notes[i][0] < tr.long + 1; i--) { const [s, e, p] = tr.notes[i], age = t - s, z = (.45 + .55 * Math.exp(-age / .15)) * Math.exp(-age / Math.max(1.2, e - s)) * Math.exp(-Math.max(0, t - e) / .1); if (z < .03) continue;
        if (tr.role == "bass") amp = Math.max(amp, z); else if (at4 < NOTES) { N.set([(p - tr.lo) / Math.max(1, tr.hi - tr.lo), age, z, tr.role == "melody" ? 0 : 1], at4 * 4); at4++ } } }
    const M = ease("M", brightest("melody", f) || smooth.M || col[2], dt, .1), G = ease("G", brightest("grand", f) || brightest("piano", f) || smooth.G || col[1], dt, .1), L = ease("L", brightest("bass", f) || smooth.L || col[0], dt, .1);
    const dark = look == "build" && to - t < .33 ? Math.max(0, (to - t - .23) / .1) : t > S.duration - 1 ? Math.max(0, S.duration - t) : 1, fl = FLOW[look], sway = base.playing ? 1 : .15;
    const src = buf[flip], dst = buf[flip = 1 - flip];
    gl.viewport(0, 0, ...size); gl.bindFramebuffer(gl.FRAMEBUFFER, dst.f); gl.useProgram(scene.p); let u = scene.u; const F = (n, v) => gl.uniform1f(u(n), v);
    [[src.t, "prev"], [tex.bands, "bands"]].forEach(([x, n], i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, x); gl.uniform1i(u(n), i) });
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 16, 1, gl.RED, gl.UNSIGNED_BYTE, Uint8Array.from(bands));
    gl.uniform2f(u("res"), ...size); gl.uniform4f(u("flow"), fl[0] * dt * sway * (1 + bass), fl[1] * dt * sway, fl[2] * dt * sway, fl[3] * dt * sway); F("keep", Math.pow(fl[4], dt));
    gl.uniform1i(u("mode"), MODES.indexOf(look)); F("wall", wall % 3600); F("since", t - from); F("sb", sb); F("total", total); F("sp", sp); F("rms", rms); F("bass", bass); F("dark", dark); F("bassAmp", amp);
    [["A", col[0]], ["B", col[1]], ["C", col[2]], ["M", M], ["G", G], ["L", L]].forEach(([n, v]) => gl.uniform3f(u(n), ...v)); gl.uniform4fv(u("N"), N); gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.useProgram(final.p); u = final.u;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, dst.t); gl.generateMipmap(gl.TEXTURE_2D); gl.uniform1i(u("pic"), 0);
    gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tex.room); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, ROOM, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); gl.uniform1i(u("room"), 1);
    gl.uniform2f(u("res"), ...size); F("dark", dark); F("lift", rms); gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  // --- opening and closing
  const awake = () => { hideAt = performance.now() + 2500 };
  const hold = async () => { try { if (on && !document.hidden) wake = await navigator.wakeLock?.request("screen") } catch { } };
  async function open() {
    if (on || !S) return; failed = ""; box.hidden = false;
    const full = box.requestFullscreen?.({ navigationUI: "hide" })?.catch(() => { });   // asked first, while the click still counts; without it the visuals fill the window
    try { if (!gl) start() } catch (e) { gl = null; console.error(e); box.hidden = true; full?.then(() => document.fullscreenElement && document.exitFullscreen()); return msg("This browser could not start the visualizer. It needs WebGL 2 with hardware acceleration turned on.") }
    on = true; box.focus({ preventScroll: true }); document.documentElement.style.overflow = "hidden"; last = performance.now(); awake(); hold(); raf = requestAnimationFrame(frame);
  }
  function close() { if (!on) return; on = false; cancelAnimationFrame(raf); box.hidden = true; document.documentElement.style.overflow = ""; wake?.release?.().catch(() => { }); wake = null;
    if (document.fullscreenElement) document.exitFullscreen().catch(() => { }); $("visual").focus({ preventScroll: true }) }
  document.addEventListener("fullscreenchange", () => { if (on && !document.fullscreenElement) close() });
  document.addEventListener("visibilitychange", hold);
  cv.addEventListener("webglcontextlost", e => { e.preventDefault(); gl = null }); cv.addEventListener("webglcontextrestored", () => { try { start() } catch { failed = "The graphics driver stopped the visualizer." } });
  box.addEventListener("pointermove", awake); box.addEventListener("pointerdown", awake); cv.addEventListener("dblclick", close);
  box.addEventListener("keydown", e => { const step = { ArrowLeft: -5, ArrowRight: 5 }[e.key]; if (e.key == "Tab") return awake(); e.stopPropagation();
    if (e.key == "Escape") close(); else if (step) { e.preventDefault(); post("transport", { action: "seek", pos: Math.max(0, pos() + step) }) }
    else if (e.code == "Space" && e.target.tagName != "BUTTON") { e.preventDefault(); $("play").onclick() } });
  $("visual").onclick = open;
  return { get on() { return on }, get info() { return { scale, size, ready: readyFor === ver, pal, cues, beatAt } }, open, close, canvas: cv };
})();
