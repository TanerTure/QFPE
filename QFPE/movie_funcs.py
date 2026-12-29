#movie funcs.py

import matplotlib.pyplot as plt
import matplotlib.animation as manimation
from matplotlib.animation import FuncAnimation,FFMpegFileWriter
import numpy as np

import SHO
#levels = np.linspace(0,.5,50)

plt.rcParams["xtick.labelsize"] = 25
plt.rcParams["ytick.labelsize"] = 25
plt.rcParams["mathtext.fontset"]="cm"
plt.rcParams["font.family"] = "STIXGeneral"


    
# def save_video_complex(vec,index,saved_data,total=0):
#     n = int(round(np.sqrt(len(vec))))
#     if(total!=0):
#         rho = Wigner.coordinate_space(vec.reshape(n,n))
#         writer,fig,ax,cb_pointer = QME_plot.start_movie(Wigner.x_vals,Wigner.y_vals,np.real(rho),name="test.mp4",index=index)
#         writer_i,fig_i,ax_i,cb_pointer_i = QME_plot.start_movie(Wigner.x_vals,Wigner.y_vals,np.imag(rho),name="test_i.mp4",index=index)
#         saved_data = [writer,fig,ax,cb_pointer,total,writer_i,fig_i,ax_i,cb_pointer_i]
#     else:
#         if(index==saved_data[4]-1):
#             finish = True
#         else:
#             finish = False
#         rho = Wigner.coordinate_space(vec.reshape(n,n))
#         saved_data[0:3] = QME_plot.continue_movie(saved_data[0],saved_data[1],saved_data[2],saved_data[3],Wigner.x_vals,Wigner.y_vals,np.real(rho),finish=finish,index=index)
#         saved_data[5:-1] = QME_plot.continue_movie(saved_data[5],saved_data[6],saved_data[7],saved_data[8],Wigner.x_vals,Wigner.y_vals,np.imag(rho),finish=finish,index=index)
#     #not including pointer
#     return saved_data



def start_movie(x,y,data,name="test",index=None):
    metadata = dict(title='QME_paper', artist='Matplotlib',
                    comment='QME')
    writer = FFMpegFileWriter(fps=2,metadata=metadata)
    fig, ax = plt.subplots(1,1,layout="compressed")
    writer.setup(fig, name, dpi=100)
    print(name)
    fig,ax,cb_pointer = make_QME_plot(fig,ax,x,y,data,cb_pointer=None,index=index)
    writer.grab_frame()

    #writer = FFMpegFileWriter_obj(fps=15, metadata=metadata)
    return writer, fig,ax, cb_pointer

def continue_movie(writer,fig,ax,cb_pointer,x,y, data, finish=False,index=None):
    #make_plot(get_eigvals(0),fig,ax)
    ax.clear()
    fig,ax =make_QME_plot(fig,ax,x,y,data,cb_pointer=cb_pointer,index=index)
    writer.grab_frame()
    if(finish==True):
        writer.finish()
    return writer,fig,ax

def make_QME_plot(fig,ax,x,y,data,xlim=10,ylim=10,cb_pointer=None,levels=np.linspace(-.5,.5,101),index=None):
                                                       #cb_pointer=None implies first_frame
    ax.set_xlim(-xlim,xlim)
    ax.set_ylim(-ylim,ylim)
    ax.tick_params(axis='y',labelsize=25)
    ax.tick_params(axis='x',labelsize=25)
    ax.set_xlabel(r"$x'$",fontsize=25)
    ax.set_ylabel(r"$x''$",fontsize=25)
    if(cb_pointer is None):
        two_D_distribution = ax.contourf(x,y, data,levels=levels,cmap="seismic")
    else:
        two_D_distribution = ax.contourf(x,y, data,levels=levels,cmap="seismic")
    sides = ['top','bottom','left','right']
    for side in sides:
        ax.spines[side].set_linewidth(2)
    if(index is not None):
        ax.text(-9,9,r"$i={}$".format(index),fontsize=15,va="top",ha="left")
        #ax.text(1,0,r"$i={}$".format(index+1))
    if(cb_pointer is None):
        cb_pointer = fig.colorbar(two_D_distribution,ax=ax)
        cb_pointer.ax.tick_params(labelsize=15)
        return fig,ax,cb_pointer
    #fig.legend(fontsize=15)
    return fig,ax


def start_movie_basis(x,y,data,n=30,name="plotting/Figures/test",index=None):
    metadata = dict(title='QME_paper', artist='Matplotlib',
                    comment='QME')
    writer = FFMpegFileWriter(fps=2,metadata=metadata)
    fig, ax = plt.subplots(1,1,layout="compressed")
    writer.setup(fig, name, dpi=100)
    print(name)
    fig,ax,cb_pointer = make_QME_plot_basis(fig,ax,x,y,data,n=n,cb_pointer=None,index=index)
    writer.grab_frame()

    #writer = FFMpegFileWriter_obj(fps=15, metadata=metadata)
    return writer, fig,ax, cb_pointer

def continue_movie_basis(writer,fig,ax,cb_pointer,x,y, data, finish=False,index=None):
    #make_plot(get_eigvals(0),fig,ax)
    ax.clear()
    fig,ax =make_QME_plot(fig,ax,x,y,data,cb_pointer=cb_pointer,index=index)
    writer.grab_frame()
    if(finish==True):
        writer.finish()
    return writer,fig,ax

def make_QME_plot_basis(fig,ax,x,y,data,n=30,cb_pointer=None,index=None):
                                                       #cb_pointer=None implies first_frame
    levels = np.linspace(-1,1,101)
    ax.set_xlim(0,n-1)
    ax.set_ylim(0,n-1)
    ax.tick_params(axis='y',labelsize=25)
    ax.tick_params(axis='x',labelsize=25)
    ax.set_xlabel(r"$x'$",fontsize=25)
    ax.set_ylabel(r"$x''$",fontsize=25)
    if(cb_pointer is None):
        two_D_distribution = ax.contourf(x,y, data,levels=levels,cmap="seismic")
    else:
        two_D_distribution = ax.contourf(x,y, data,levels=levels,cmap="seismic")
    sides = ['top','bottom','left','right']
    for side in sides:
        ax.spines[side].set_linewidth(2)
    if(index is not None):
        ax.text(-9,9,r"$i={}$".format(index),fontsize=15,va="top",ha="left")
        #ax.text(1,0,r"$i={}$".format(index+1))
    if(cb_pointer is None):
        cb_pointer = fig.colorbar(two_D_distribution,ax=ax)
        cb_pointer.ax.tick_params(labelsize=15)
        return fig,ax,cb_pointer
    #fig.legend(fontsize=15)
    return fig,ax

def make_video_complex(rhos, num_points=512, save_name="test"):
    '''
    Runs movie calculation for all rhos passed in 
    '''
    x_vals = np.linspace(-10, 10, num_points)
    y_vals = np.linspace(-10, 10, num_points)
    num_time_points = rhos.shape[0]
    rho_coord=SHO.to_coordinate_space(rhos[0], left_limit=-10, right_limit=10, num_points=num_points)
    writer,fig, ax, cb_pointer = start_movie(x_vals, y_vals, np.real(rho_coord), name=f"{save_name}_real.mp4")
    writer_i, fig_i, ax_i, cb_pointer_i=start_movie(x_vals, y_vals, np.imag(rho_coord), name=f"{save_name}_imag.mp4")
    for i in range(1, num_time_points):
        print(f"{i-1}/{num_time_points-1} completed")
        rho_coord = SHO.to_coordinate_space(rhos[i], left_limit=-10, right_limit=10, num_points=num_points)
        finish = True if (i == num_time_points - 1) else False
        writer, fig, ax = continue_movie(writer, fig, ax, cb_pointer, x_vals, y_vals, np.real(rho_coord), finish=finish)   
        writer_i, fig_i, ax_i = continue_movie(writer_i, fig_i, ax_i, cb_pointer_i, x_vals, y_vals, np.imag(rho_coord), finish=finish)
    return (writer, fig, ax, cb_pointer), (writer_i, fig_i, ax_i, cb_pointer_i)

    