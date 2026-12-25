(function(){
 var cv=document.getElementById('drop'),sl=document.getElementById('cut'),box=cv.parentNode;
 var calm=matchMedia('(prefers-reduced-motion: reduce)').matches;
 var gl=cv.getContext('webgl2',{alpha:false,antialias:true});
 if(!gl){sl.closest('.cutter').hidden=true;return}
 var raw=atob(window.DROP),n=raw.length/4,a=new Float32Array(n*4),M=46;
 for(var i=0;i<n;i++){var b=((raw.charCodeAt(i*4))|(raw.charCodeAt(i*4+1)<<8)|(raw.charCodeAt(i*4+2)<<16)|(raw.charCodeAt(i*4+3)<<24))>>>0;
  a[i*4]=(b&1023)/1023*2*M-M;a[i*4+1]=(b>>>10&1023)/1023*2*M-M;a[i*4+2]=(b>>>20&1023)/1023*2*M-M;a[i*4+3]=b>>>30}
 var vs='#version 300 es\nlayout(location=0) in vec4 a;uniform mat3 R;uniform float cut,px;uniform vec2 half_;out vec3 op;out float vr;flat out int sp;'+
 'void main(){vec3 p=a.xyz;float o=p.z-cut;float k=1.-smoothstep(.0,1.1,o);p.z+=max(o,0.)*1.2;vr=1.03*k;op=a.xyz;sp=int(a.w+.5);vec3 q=R*p;float w=150./(150.-q.z);'+
 'gl_Position=vec4(q.xy*w/half_,-q.z/64.,1.);gl_PointSize=k<.4?0.:2.*vr*w*px;if(k<.4)gl_Position=vec4(9.);}';
 var fs='#version 300 es\nprecision highp float;in vec3 op;in float vr;flat in int sp;uniform mat3 R;uniform float cut;out vec4 o;'+
 'void main(){vec2 c=gl_PointCoord*2.-1.;c.y=-c.y;float d=dot(c,c);float aa=fwidth(d);float al=1.-smoothstep(1.-aa,1.,d);if(al<=.01)discard;'+
 'vec3 n=vec3(c,sqrt(max(0.,1.-d)));gl_FragDepth=gl_FragCoord.z-n.z*vr/128.;'+
 'vec3 no=transpose(R)*n;vec3 ps=op+no*vr;float s1=29.6-length(ps),s2=cut+.9-ps.z;vec3 out_=s2<s1?vec3(0.,0.,1.):normalize(op);float s=max(min(s1,s2)-.5,0.);'+
 'float occ=max(exp(-s*.52),.2);if(length(op)>32.)occ=1.;vec3 ov=R*out_;vec3 L=normalize(vec3(-.45,.62,.66));float h=dot(n,L)*.5+.5;float m=dot(ov,L)*.5+.5;'+
 'float lit=(.56+.58*h*h)*mix(.80,1.08,m)*(.72+.28*dot(n,ov))*mix(.50,1.,occ)*mix(.72,1.,occ);'+
 'vec3 col=sp==0?vec3(.47,.51,.55):sp==1?vec3(.70,.73,.76):sp==2?vec3(.13,.36,.57):vec3(.45,.65,.82);'+
 'col=col*lit*1.22;o=vec4(min(col,1.),al);}';
 function sh(t,s){var x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);if(!gl.getShaderParameter(x,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(x));return x}
 var p=gl.createProgram();gl.attachShader(p,sh(gl.VERTEX_SHADER,vs));gl.attachShader(p,sh(gl.FRAGMENT_SHADER,fs));gl.linkProgram(p);gl.useProgram(p);
 gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ARRAY_BUFFER,a,gl.STATIC_DRAW);gl.enableVertexAttribArray(0);gl.vertexAttribPointer(0,4,gl.FLOAT,false,0,0);
 gl.enable(gl.DEPTH_TEST);gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
 var U={};['R','cut','px','half_'].forEach(function(k){U[k]=gl.getUniformLocation(p,k)});
 var v=0,yaw=0,pit=0,q=false;
 function draw(){q=false;var W=cv.width,H=cv.height;if(!W||!H)return;gl.viewport(0,0,W,H);gl.clearColor(1,1,1,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  var e=v*v*(3-2*v),y=-.12-.50*e+yaw,x=.10+.24*e+pit,cy=Math.cos(y),sy=Math.sin(y),cx=Math.cos(x),sx=Math.sin(x),hh=37.2,asp=W/H,px=H/(2*hh);if(asp<1)px=W/(2*hh);
  gl.uniformMatrix3fv(U.R,false,[cy,sx*sy,-cx*sy,0,cx,sx,sy,-sx*cy,cx*cy]);gl.uniform1f(U.cut,33*(1-v));gl.uniform1f(U.px,px);gl.uniform2f(U.half_,W/2/px,H/2/px);gl.drawArrays(gl.POINTS,0,n)}
 function ask(){if(!q){q=true;requestAnimationFrame(draw)}}
 function size(){var r=box.getBoundingClientRect(),d=Math.min(2,window.devicePixelRatio||1);cv.width=Math.round(r.width*d);cv.height=Math.round(r.height*d);draw()}
 function set(x){v=x;sl.value=Math.round(x*100);ask()}
 cv.snap=function(x){v=x;draw();return cv.toDataURL('image/png')};
 box.classList.add('live');size();new ResizeObserver(size).observe(box);
 var auto=true;sl.addEventListener('input',function(){auto=false;v=sl.value/100;ask()});
 var g=null;cv.addEventListener('pointerdown',function(e){g=[e.clientX,e.clientY,yaw,pit];cv.setPointerCapture(e.pointerId)});
 cv.addEventListener('pointermove',function(e){if(!g)return;yaw=g[2]+(e.clientX-g[0])*.008;pit=Math.max(-1.1,Math.min(1.1,g[3]+(e.clientY-g[1])*.006));ask()});
 ['pointerup','pointercancel'].forEach(function(t){cv.addEventListener(t,function(){g=null})});
 if(calm)set(1);else{set(0);setTimeout(function(){var t0=0;requestAnimationFrame(function f(t){if(!auto)return;t0=t0||t;var k=Math.min(1,(t-t0)/2100);set(k<.5?2*k*k:1-Math.pow(-2*k+2,2)/2);if(k<1)requestAnimationFrame(f)})},900)}
})();
