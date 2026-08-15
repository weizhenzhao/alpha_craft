import gc
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from qs101.ai.dnn0623_modified import loss_optimizer_learningrate,EarlyStopping,early_stopping_trigger
from qs101.ai.util0623_modified import MongoData,DNN,MyLoader

import warnings
warnings.filterwarnings('ignore')

import sys
import time as tm
# region GeneralSetting: record system Part 1
############################################################################
current_time_str = tm.strftime('%Y-%m-%d %H:%M:%S', tm.localtime())
file_name = 'code_run_at_' + current_time_str
with open(__file__) as file1:
    file2= open(file_name,'w')
    print('\n'.join(file1.read().split('\n')), file=file2)
    file2.close()
###########################################################################
file_name2 =file_name + 'output'
file3= open(file_name2,'w')
sys.stdout= file3

############################################################################
# endregion GeneralSetting: record system Part 1


def sliding_test(MyModel,period_end_date_series,lag_day, train_val_test_day, train_ratio, val_ratio, sample_interval, X_ndarray,
            Y_ndarray,batch_size,lstm_num, hidden_layer1, hidden_layer2, hidden_layer3, epochs,dropout,learning_rate,early_stop_nums,early_stop_delta
                 ,nn_parameter_saving_directory,date_ndarray,code_ndarray,one_day_step, pred_table_name,metric_table_name,db_name):

    dnn=DNN()
    mongodata=MongoData()
    global device
    performance_dict = {}
    first_period_end_date_flag = 1
    for period_end_date in period_end_date_series:
        period_end_date_index_int = list(period_end_date_series.index[period_end_date_series == period_end_date])[0]
        print(period_end_date)
        print(period_end_date_index_int)
        performance_dict = dnn.performance_initiation_all(performance_dict)
        x_train, x_val, x_test, y_train, y_val, y_test = dnn.construct_all_set_sample(
            period_end_date_index_int, lag_day, train_val_test_day, train_ratio, val_ratio, sample_interval, X_ndarray,
            Y_ndarray)
        train_dataset = MyLoader(x_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_dataset = MyLoader(x_val, y_val)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True)
        print('data loading is done!!')
        print(x_train.shape)
        print(x_val.shape)
        print(x_test.shape)

        model = MyModel(x_train.shape[-1], lstm_num, hidden_layer1, hidden_layer2, hidden_layer3, dropout)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  ##################$$$$$$$$$$
        first_period_end_date_flag = dnn.print_model_summary(model, batch_size, lag_day, x_train.shape[-1],
                                                                      device, first_period_end_date_flag)
        model = nn.DataParallel(model)
        model.to(device)
        criterion, optimizer, lr_opt = loss_optimizer_learningrate(learning_rate, model)

        result_epoch = 0
        early_stopping = EarlyStopping(mode="rule", metrics="rule", patience=early_stop_nums,
                                                       delta=early_stop_delta,
                                                       nn_parameter_saving_directory=nn_parameter_saving_directory, epochs=epochs)
        for epoch in range(epochs):
            model.train()
            for i, (batch_x, batch_y) in enumerate(train_loader):
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                outputs, batch_y = outputs.squeeze(), batch_y.squeeze()
                performance_dict = dnn.train_batch_performance(performance_dict, batch_y, outputs, loss)
            performance_dict = dnn.train_epoch_performance(performance_dict, train_loader)
            lr_opt.step()
            model.eval()
            with torch.no_grad():
                for batch_val_x, batch_val_y in val_loader:
                    batch_val_x, batch_val_y = batch_val_x.to(device), batch_val_y.to(device)
                    outputs = model(batch_val_x)
                    performance_dict = dnn.val_batch_performance(performance_dict, criterion, batch_val_y,
                                                                          outputs)
                performance_dict = dnn.val_epoch_performance(performance_dict, val_loader)

            current_lr = optimizer.param_groups[0]['lr']
            flag = dnn.print_epoch_info(performance_dict, epoch, epochs, current_lr)

            # result_epoch = epoch - early_stopping.counter
            early_stop_flag, early_stopping = early_stopping_trigger(performance_dict, early_stopping,
                                                                                     model, epoch, period_end_date)
            #print(epoch)  ###
            #print(result_epoch)  ###
            if early_stop_flag:
                print("Early stopping triggered")
                result_epoch = epoch - early_stop_nums +1
                break
            elif epoch == epochs-1:
                result_epoch = epoch +1

        # model.load_state_dict(torch.load(nn_parameter_saving_directory))
        # model.eval()
        # test_dataset = MyLoader(x_test, y_test)
        # test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        # with torch.no_grad():
        #     for batch_test_x, batch_test_y in test_loader:
        #         batch_test_x, batch_test_y = batch_test_x.to(device), batch_test_y.to(device)
        #         outputs = model(batch_test_x)
        #         performance_dict = dnn.test_batch_performance(performance_dict, criterion, batch_test_y,
        #                                                                outputs)
        #     performance_dict = dnn.test_performance(performance_dict, test_loader)
        # print(date_ndarray[period_end_date_index_int - 1])

        # for i in range(0, int(train_val_test_day * (1 - train_ratio - val_ratio)), sample_interval):
        #     x_oneday, y_oneday, oneday_code = dnn.load_one_day_sample(period_end_date_index_int - i, lag_day,
        #                                                                        X_ndarray, Y_ndarray, code_ndarray)
        #     x_oneday = torch.from_numpy(x_oneday).float()
        #     x_oneday = x_oneday.to(device)
        #     y_oneday_pred = model(x_oneday).squeeze().cpu().detach().numpy()
        #     performance_dict = dnn.test_oneday_performance(performance_dict, y_oneday_pred, y_oneday)
        #     flag = mongodata.prediction_insert_db(i, one_day_step, y_oneday_pred, oneday_code, pred_table_name,db_name
        #                                              ,code_ndarray, date_ndarray,period_end_date_index_int)
        # flag = mongodata.performance_insert_db(performance_dict, metric_table_name, db_name,result_epoch, date_ndarray,period_end_date_index_int)
        del x_train, x_val, x_test, y_train, y_val, y_test, model
        gc.collect()

# region GeneralSetting: record system Part 2
file3.close()####################################$$$$
file3= open(file_name2,'a')
print('*'*100, file=file3)
print('\n'+'*'*100, file=file3)
current_time_str = tm.strftime('%Y-%m-%d %H:%M:%S', tm.localtime())
print('\n'+'#'*20 +'   done_at_' + current_time_str +'   '+'#'*20, file=file3)
print('#'*300, file=file3)
file3.close()
# endregion GeneralSetting: record system Part 2