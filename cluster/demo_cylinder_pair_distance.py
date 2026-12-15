"""Convex hand-hull/cylinder separation with analytic support-plane bounds.

Cylinders retain their exact radius and length: no polygon approximation.
Zero denotes touching or overlap, not penetration depth. Native collision
audits remain required. Other box/mesh pairs use the existing verifier.
"""
import mujoco
import numpy as np
from scipy.optimize import minimize
from demo_convex_pair_distance import ConvexDistances, controls as polytope_controls


class CylinderDistances(ConvexDistances):
    def distance(self, data, g, h, limit=.02):
        m=self.model
        cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER
        if m.geom_type[g]==cylinder:
            g,h=h,g
        if m.geom_type[h]!=cylinder:
            return super().distance(data,g,h,limit)
        vertices,planes=self.polytope(g)
        ra=data.geom_xmat[g].reshape(3,3);rb=data.geom_xmat[h].reshape(3,3)
        transform=rb.T@ra
        translation=rb.T@(data.geom_xpos[g]-data.geom_xpos[h])*1000
        vertices=vertices@transform.T+translation
        radius,height=m.geom_size[h,:2]*1000
        extent=np.array([radius,radius,height])
        aabb=np.maximum(np.maximum(vertices.min(0)-extent,-extent-vertices.max(0)),0)
        if np.linalg.norm(aabb)>=limit*1000:return limit
        aa=planes[:,:3]@transform.T;ba=-planes[:,3]+aa@translation
        def objective(x):
            delta=x[:3]-x[3:]
            return .5*float(delta@delta),np.r_[delta,-delta]
        def constraints(x):
            return np.r_[ba-aa@x[:3],radius-np.linalg.norm(x[3:5]),height-x[5],height+x[5]]
        def jacobian(x):
            jac=np.zeros((len(ba)+3,6));jac[:len(ba),:3]=-aa
            length=np.linalg.norm(x[3:5])
            if length>1e-12:jac[-3,3:5]=-x[3:5]/length
            jac[-2,5]=-1;jac[-1,5]=1
            return jac
        first=vertices.mean(0);second=first.copy()
        second[2]=np.clip(second[2],-height,height)
        norm=np.linalg.norm(second[:2])
        if norm>radius:second[:2]*=radius/norm
        result=minimize(objective,np.r_[first,second],jac=True,method='SLSQP',
                        constraints=[dict(type='ineq',fun=constraints,jac=jacobian)],
                        options=dict(ftol=1e-14,maxiter=250))
        if np.min(constraints(result.x)) < -1e-5:
            raise ValueError('Cylinder-distance witnesses outside collision shapes')
        delta=result.x[3:]-result.x[:3];upper=float(np.linalg.norm(delta))
        if upper<1e-6:return 0.
        normal=delta/upper
        cylinder_support=radius*np.linalg.norm(normal[:2])+height*abs(normal[2])
        lower=max(0.,float(-cylinder_support-np.max(vertices@normal)))
        if upper-lower>1e-4:
            raise ValueError(f'Cylinder distance uncertified: {lower,upper}, {result.message}')
        return min(limit,upper/1000)


def controls():
    rows=polytope_controls()
    from scipy.spatial.transform import Rotation
    for angle in (0.,.73):
        rotation=Rotation.from_euler('xyz',[angle,-angle/2,angle/3])
        quat=rotation.as_quat()[[3,0,1,2]]
        for axis in (0,2):
            for displacement in (.08,.1005,.11,.2):
                offset=np.zeros(3);offset[axis]=displacement;offset=rotation.apply(offset)
                q=' '.join(map(str,quat));p=' '.join(map(str,offset))
                xml=f'<mujoco><worldbody><geom type="box" size=".05 .05 .05" quat="{q}"/><geom type="cylinder" size=".05 .05" pos="{p}" quat="{q}"/></worldbody></mujoco>'
                m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m);mujoco.mj_forward(m,d)
                query=CylinderDistances(m);gap=query.distance(d,0,1);reverse=query.distance(d,1,0)
                expected=min(.02,max(0.,displacement-.1))
                assert abs(gap-expected)<1e-7 and abs(reverse-gap)<1e-7,(gap,reverse,expected)
                rows.append(dict(rotation_rad=angle,axis=axis,displacement_m=displacement,distance_m=gap,expected_m=expected))
    return rows


if __name__=='__main__':
    import json
    print(json.dumps(controls()))
