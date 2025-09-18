# -*- coding:utf8 -*-

import os
import random
import math
import rasterio
import rasterio.warp
#from globalmaptiles import GlobalMercator

#将经纬度转换成Row Col
def LatLongToRowCol(latLong, level):
    return int(math.floor((latLong + 180) / 360 * (1 << level)))
#将RowCol转换成经纬度
def RowColToLatLong(rowCol, level):
	return rowCol * 360.0 / (1 << level) - 180

def test_rowcol():
    input_data = '145577_211327_18' #'158454_214829_18'
    row, col, zoom_level = [int(one) for one in input_data.split('_')]

    lat, long = RowColToLatLong(row, zoom_level), RowColToLatLong(col, zoom_level)
    print((lat, long))

def test_getLeftBottomRightTop():
    #CRS: 4326 
    input_data = '37727_53108_16' #'158454_214829_18'
    bottom, left, zoom_level = [int(one) for one in input_data.split('_')]


    bottom_long, left_lat = RowColToLatLong(bottom, zoom_level), RowColToLatLong(left, zoom_level)
    top_long, right_lat = RowColToLatLong(bottom+1, zoom_level), RowColToLatLong(left+1, zoom_level)

    print((bottom_long, left_lat, top_long, right_lat))

'''def convert_loc():
    left, top = 55191, 24870
    zoom = 16
    gx_col, gy_row = left, top 
    
    mercator = GlobalMercator()
    
    tx = gx_col
    ty = (2**zoom - 1) - gy_row 
    
    minLat, minLon, maxLat, maxLon = mercator.TileLatLonBounds(tx, ty, zoom)
    print((minLat, minLon, maxLat, maxLon))
    print(((minLat+maxLat)/2, (minLon+maxLon)/2))'''

def convertLonLat2RowCol():
    #Lat = 28.60246229763617
    #Lon = 115.97385670988201

    Lon, Lat = 120.15915192360626,33.406239837704994
    
    zoom = 16
    row = LatLongToRowCol(Lat, zoom)
    col = LatLongToRowCol(Lon, zoom)
    print((str(row)+'_'+str(col)+'_'+str(zoom)))

def convert4326To3857():
    old_left, old_bottom, old_right, old_top = 76.7732925415039, 39.229225158691406, 76.77496337890625, 39.23051834106445
    old_crs = 'EPSG:4326'
    new_crs = 'EPSG:3857'

    left, bottom, right, top = rasterio.warp.transform_bounds(old_crs, new_crs, old_left, old_bottom, old_right, old_top)

    print(str(left)+','+str(bottom)+','+str(right)+','+str(top))


if __name__ == '__main__':
    #根据'145577_211327_18'，获取对应区域的中心点经纬度坐标
    #test_rowcol()

    #根据'145577_211327_18'，获取对应区域的左下角和右上角的经纬度坐标
    #test_getLeftBottomRightTop()

    convertLonLat2RowCol()

    #convert4326To3857()
    