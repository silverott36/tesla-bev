import moderngl as gl

from mesh import car, human, signal
from scenery import build, path
from tracking import actors
from world import cv, np, rotation

VERT = """#version 330
in vec3 position,normal,tint;
in float material;
uniform vec3 origin;
uniform mat2 spin,view;
uniform vec2 center;
uniform vec4 eye;
uniform float aspect;
out vec3 col,n,p;
out float mat;
void main(){
    vec2 q=view*(origin.xy+spin*position.xy-center);
    p=vec3(q,position.z+origin.z);
    col=tint;mat=material;
    n=material>=3.5?normal:vec3(view*spin*normal.xy,normal.z);
    float y=p.y+eye.x,z=p.z-eye.y;
    float f=eye.z,a=eye.w;
    float depth=y*cos(a)-z*sin(a);
    gl_Position=vec4(p.x*f/aspect,(y*sin(a)+z*cos(a))*f+depth*.253*smoothstep(1.,34.,p.y),depth*1.002-0.4,depth);
}
"""

FRAG = """#version 330
in vec3 col,n,p;
in float mat;
uniform vec4 eye;
uniform float alpha;
out vec4 result;
void main(){
    vec3 bg=vec3(.958,.958,.966);
    vec3 c=col;
    float opacity=alpha;
    vec3 V=normalize(vec3(0.,-eye.x,eye.y)-p);
    if(mat<2.5){
        vec3 N=normalize(n);
        if(dot(N,V)<0.)N=-N;
        vec3 R=reflect(-V,N);
        float edge=pow(1.-clamp(dot(N,V),0.,1.),3.);
        float key=max(dot(N,normalize(vec3(-.6,-.18,1.))),0.);
        float rim=max(dot(N,normalize(vec3(.8,.6,.38))),0.);
        float sky=smoothstep(-.19,.42,R.z);
        float belt=exp(-pow(abs(R.z-.14)*13.,2.));
        float panel=exp(-pow(abs(R.x+.48)*5.,2.))*sky;
        c*=.68+.29*key+.16*rim+.065*N.z;
        c*=.67+.33*smoothstep(.1,.84,p.z);
        if(mat>.5){
            c+=vec3(.96,.98,1.)*(.071*sky+.145*belt+.135*panel+.16*edge);
            c+=vec3(.38)*pow(max(dot(R,normalize(vec3(-.55,.6,.53))),0.),72.);
        }
        if(mat>1.5){
            c=col*(.68+.3*sky)+vec3(.94,.97,1.)*(.03+.07*sky+.075*panel+.14*edge+.028*belt+.20*exp(-pow(abs(R.y-.96)*8.,2.)));
        }
    }else if(mat>3.5 && mat<4.5){
        vec2 q=abs(n.xy);
        float dist=length(max(q-vec2(.38,.53),0.)*vec2(2.75,3.35));
        opacity*=.39*exp(-dist*dist*1.65)+.34*(1.-smoothstep(.48,.89,dist));
        c=vec3(.098,.097,.122);
    }else if(mat>4.5){
        float w=abs(n.x);
        float front=1.-smoothstep(n.z-.1,n.z+.24,n.y);
        float chev=1.-smoothstep(.24,.31,abs(fract((n.y-.61*w)/1.42)-.5));
        float mark=(1.-smoothstep(7.6,8.,n.y))*smoothstep(1.6,1.9,n.y)*chev;
        c=mix(vec3(.10,.48,.97),vec3(.34,.66,1.),.25*w+.78*mark);
        c*=1.-.54*(1.-smoothstep(.07,.19,abs(n.y-n.z+.12)));
        opacity*=(.225+.61*front)*(1.-smoothstep(30.,62.,n.y));
    }
    
    if(mat>5.5) { c=col; opacity=alpha*(1.-smoothstep(1.,5.,-p.y)); }
    float fog=smoothstep(23.,83.,length(p.xy));
    fog=max(fog,smoothstep(14.,27.,abs(p.x)));
    if(mat>3.5 && mat<5.5)opacity*=1.-fog;
    else c=mix(c,bg,fog);
    result=vec4(c,opacity);
}
"""


class Screen:
    def __init__(self, d, r, tracks, width, height, ss=2):
        self.d, self.r, self.tracks = d, r, tracks
        self.size = width, height
        self.ctx = ctx = gl.create_standalone_context()
        self.prog = p = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.fbo = ctx.simple_framebuffer((width * ss, height * ss), components=4)

        self.fbo.use()
        ctx.enable(gl.BLEND | gl.DEPTH_TEST)
        ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        self.ss = ss
        self.meshes = {}
        p["aspect"].value = width / height
        self.add("road", build(r))
        for style in {a["style"] for a in tracks} | {"ego"}:
            if style in ("walker", "cycle"):
                for i in range(20):
                    self.add(style + str(i), human(i * np.pi / 10, style == "cycle"))
            else:
                self.add(style, car(style))
        self.add("braking", car("ego", True))
        for k in range(3):
            self.add("signal" + str(k), signal(k))
            self.add("guidance" + str(k), signal(k, True))
        self.gradient = np.gradient(d.speed, d.t)
        self.turn = np.gradient(d.heading, d.t)
        self.bg = (0.958, 0.958, 0.966, 1.0)
        self.add("route", path(d, 0, 10))

    def add(self, k, data):
        b = self.ctx.buffer(data)
        vao = self.ctx.vertex_array(
            self.prog, [(b, "3f 3f 3f 1f", "position", "normal", "tint", "material")]
        )
        self.meshes[k] = (vao, b)

    def draw(self, key, xyz=(0, 0, 0), angle=0.0, alpha=1.0):
        p = self.prog
        p["origin"].value = tuple(map(float, xyz))
        p["spin"].write(rotation(angle).astype("f").tobytes())
        p["alpha"].value = float(alpha)
        self.meshes[key][0].render()

    def frame(self, t):
        d, r = self.d, self.r
        s, pos, h = d.pose(t)
        speed = np.interp(t, d.t, d.speed)
        # Modest adaptive pullback, with filtered yaw anticipation.
        fast = np.clip(speed / 32, 0, 1)
        self.fbo.use()
        self.fbo.clear(*self.bg, depth=1.0)
        p = self.prog
        p["view"].write(
            rotation(h + 0.19 * np.interp(t, d.t, self.turn)).T.astype("f").tobytes()
        )
        p["center"].value = tuple(pos)
        p["eye"].value = (
            13.65 + fast * 0.85,
            10.25 + fast * 0.25,
            2.02,
            0.336 - fast * 0.022,
        )
        self.draw("road")
        stop = np.clip(7.8 + speed * 1.45, 7.8, 42)
        for light in r.lights:
            if s < light["s"] < s + 65:
                j = min(r.junctions, key=lambda j: abs(j[1] - light["s"]), default=None)
                primary = min(light["heads"], key=lambda a: abs(a["x"]))
                state = self.state(primary, t)
                if state == 0 and j and j[0] > s:
                    stop = min(stop, max(3.1, j[0] - s - 0.49))
        if d.highway:
            for actor, center, _, _, fade in actors(d, self.tracks, t):
                x, y = (center - pos) @ rotation(h).T
                if abs(x) < 1.45 and y > 6:
                    stop = min(
                        stop,
                        max(4.0, y - 3.05)
                        + max(0.0, abs(x) - 0.72) * 15
                        + (1 - fade) * 40,
                    )
        self.meshes["route"][1].write(path(d, s, stop))
        self.draw("route")
        for light in r.lights:
            z = light["s"]
            if not 1 < z - s < 80:
                continue
            for head in light["heads"]:
                x = head["x"]
                xy = d.toxy(z, x)
                state = self.state(head, t)
                self.draw(
                    ("guidance" if head["high"] or x > 0 else "signal") + str(state),
                    (*xy, 4.94 if head["high"] else 3.42),
                    np.interp(z, d.grid, d.h),
                    min(1, (z - s - 1) / 5),
                )
        for a, xy, ang, v, alpha in actors(d, self.tracks, t):
            x, y = (xy - pos) @ rotation(h).T
            if not d.highway and a["style"] not in ("walker", "cycle"):
                z = s + y
                if x > r.sample(z, r.right) + 1 and not any(
                    lo < z < hi for lo, hi in r.junctions
                ):
                    continue

            key = a["style"]
            if key in ("walker", "cycle"):
                key += str(int(t * 18) % 20 if v > 0.32 else 0)
            self.draw(key, (*xy, 0), ang, alpha)
        brake = (
            np.interp(t, d.t, d.brake) > 0.5 or np.interp(t, d.t, self.gradient) < -1.15
        )
        self.draw("braking" if brake else "ego", (*pos, 0), h)
        raw = self.fbo.read(components=4, alignment=1)
        img = np.frombuffer(raw, np.uint8).reshape(self.fbo.height, self.fbo.width, 4)[
            ::-1
        ]
        return cv.resize(img, self.size, interpolation=cv.INTER_AREA)[:, :, :3].copy()

    @staticmethod
    def state(head, t):
        return (
            [c for tm, c in head["phases"] if tm <= t + 1e-4][-1]
            if t >= head["phases"][0][0]
            else head["phases"][0][1]
        )
